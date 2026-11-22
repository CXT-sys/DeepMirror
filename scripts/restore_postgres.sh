#!/usr/bin/env bash
# PostgreSQL 恢复（会先删除同名对象，请务必确认目标数据库）。
# 用法：
#   set -a; . ./.env; set +a
#   ./scripts/restore_postgres.sh backups/agent-20260101-120000.dump
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <backup-file.dump>" >&2
  exit 1
fi
BACKUP="$1"
if [[ ! -f "$BACKUP" ]]; then
  echo "Backup file not found: ${BACKUP}" >&2
  exit 1
fi

echo "Restoring '${BACKUP}' into database '${POSTGRES_DB:-agent}' ..."
echo "This will DROP and recreate objects in that database. Ctrl-C to abort."
sleep 3

docker compose exec -T postgres \
  pg_restore -U "${POSTGRES_USER:-agent}" -d "${POSTGRES_DB:-agent}" \
  --clean --if-exists --no-owner --no-privileges < "${BACKUP}"

echo "Restore finished. Rebuilding the Qdrant vector index from PostgreSQL ..."
docker compose exec api python -m scripts.reindex_memories
echo "Restore complete."
