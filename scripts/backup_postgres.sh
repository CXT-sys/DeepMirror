#!/usr/bin/env bash
# PostgreSQL 备份（自定义格式，可直接用于 pg_restore）。
# 用法：
#   set -a; . ./.env; set +a
#   ./scripts/backup_postgres.sh [输出目录]
set -euo pipefail

cd "$(dirname "$0")/.."
OUT_DIR="${1:-backups}"
mkdir -p "$OUT_DIR"
STAMP="$(date +%Y%m%d-%H%M%S)"
TARGET="${OUT_DIR}/agent-${STAMP}.dump"

echo "Dumping PostgreSQL database '${POSTGRES_DB:-agent}' to ${TARGET} ..."
docker compose exec -T postgres \
  pg_dump -U "${POSTGRES_USER:-agent}" -d "${POSTGRES_DB:-agent}" -Fc \
  > "${TARGET}"

echo "Backup written: ${TARGET} ($(du -h "${TARGET}" | cut -f1))"
echo "Remember: Qdrant can be rebuilt from PostgreSQL with:"
echo "  docker compose exec api python -m scripts.reindex_memories"
