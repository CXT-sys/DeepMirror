/**
 * PostgreSQL-backed session sync.
 *
 * IndexedDB stays a local cache / offline fallback, but PostgreSQL is the
 * authoritative store for history. The browser authenticates with the
 * application access token (never the upstream DeepSeek key).
 */
import { useSettings } from '../settings.js'
import type { Session, SessionSummary } from './types.js'

const BASE = ''
const SAVE_DEBOUNCE_MS = 600

export class RemoteError extends Error {
  constructor(
    readonly status: number,
    message: string
  ) {
    super(message)
    this.name = 'RemoteError'
  }
}

const headers = (): Record<string, string> => {
  const token = useSettings.getState().apiKey ?? ''
  return {
    'Content-Type': 'application/json',
    ...(token ? { 'X-API-Key': token } : {}),
  }
}

const request = async (path: string, init: RequestInit = {}): Promise<Response> => {
  const response = await fetch(`${BASE}${path}`, {
    ...init,
    headers: { ...headers(), ...(init.headers as Record<string, string> | undefined) },
  })
  if (!response.ok) {
    let message = response.statusText
    try {
      const body = (await response.json()) as { detail?: string; error?: { message?: string } }
      message = body.detail || body.error?.message || message
    } catch {
      // Non-JSON error body.
    }
    throw new RemoteError(response.status, message || `HTTP ${response.status}`)
  }
  return response
}

/** 返回 null 表示远端不可用，调用方应退回本地缓存。 */
export const listSessions = async (): Promise<SessionSummary[] | null> => {
  try {
    const response = await request('/ui/sessions')
    const body = (await response.json()) as { results?: SessionSummary[] }
    return Array.isArray(body.results) ? body.results : []
  } catch (error) {
    reportRemoteError('list sessions')(error)
    return null
  }
}

export const getSession = async (id: string): Promise<Session | null | undefined> => {
  try {
    const response = await request(`/ui/sessions/${encodeURIComponent(id)}`)
    return (await response.json()) as Session
  } catch (error) {
    if (error instanceof RemoteError && error.status === 404) {
      return null
    }
    reportRemoteError('load session')(error)
    return undefined
  }
}

const pending = new Map<string, { timer: ReturnType<typeof setTimeout>; session: Session }>()

const send = async (session: Session): Promise<void> => {
  try {
    await request(`/ui/sessions/${encodeURIComponent(session.id)}`, {
      method: 'PUT',
      body: JSON.stringify(session),
    })
  } catch (error) {
    reportRemoteError('save session')(error)
  }
}

/** 流式输出期间合并高频写入，避免每个 token 都发一次请求。 */
export const scheduleSave = (session: Session): void => {
  const current = pending.get(session.id)
  if (current) {
    clearTimeout(current.timer)
  }
  const timer = setTimeout(() => {
    pending.delete(session.id)
    void send(session)
  }, SAVE_DEBOUNCE_MS)
  pending.set(session.id, { timer, session })
}

export const flushSaves = async (): Promise<void> => {
  const tasks: Promise<void>[] = []
  for (const [id, entry] of pending) {
    clearTimeout(entry.timer)
    pending.delete(id)
    tasks.push(send(entry.session))
  }
  await Promise.allSettled(tasks)
}

export const cancelSave = (id: string): void => {
  const entry = pending.get(id)
  if (entry) {
    clearTimeout(entry.timer)
    pending.delete(id)
  }
}

export const cancelSaves = (): void => {
  for (const entry of pending.values()) {
    clearTimeout(entry.timer)
  }
  pending.clear()
}

export const saveNow = (session: Session): Promise<void> => send(session)

export const rename = async (id: string, title: string): Promise<void> => {
  try {
    await request(`/ui/sessions/${encodeURIComponent(id)}`, {
      method: 'PATCH',
      body: JSON.stringify({ title }),
    })
  } catch (error) {
    reportRemoteError('rename session')(error)
  }
}

export const remove = async (id: string): Promise<void> => {
  try {
    await request(`/ui/sessions/${encodeURIComponent(id)}`, { method: 'DELETE' })
  } catch (error) {
    if (!(error instanceof RemoteError && error.status === 404)) {
      reportRemoteError('delete session')(error)
    }
  }
}

export const exportAll = async (): Promise<Session[] | null> => {
  try {
    const response = await request('/ui/sessions-export')
    const body = (await response.json()) as { sessions?: Session[] }
    return Array.isArray(body.sessions) ? body.sessions : []
  } catch (error) {
    reportRemoteError('export sessions')(error)
    return null
  }
}

export const importAll = async (
  sessions: Session[],
  replace = true
): Promise<boolean> => {
  try {
    await request('/ui/sessions/import', {
      method: 'POST',
      body: JSON.stringify({ sessions, replace }),
    })
    return true
  } catch (error) {
    reportRemoteError('import sessions')(error)
    return false
  }
}

export const reportRemoteError = (action: string) => (error: unknown) => {
  // eslint-disable-next-line no-console
  console.warn(`[remote] ${action} failed`, error)
}
