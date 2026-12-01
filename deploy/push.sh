#!/usr/bin/env bash
# 从开发机推代码到服务器并重启。不覆盖服务器上的 .env、models、samples、outputs。
# 用法: deploy/push.sh [root@47.93.203.28]
set -euo pipefail
HOST="${1:-root@47.93.203.28}"
DIR=/root/workspace/qido-tennis
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COPYFILE_DISABLE=1 tar -C "$ROOT" --no-xattrs \
  --exclude=.venv --exclude=.git --exclude=.env --exclude=deploy/remote.env \
  --exclude=outputs --exclude=models --exclude=samples --exclude=__pycache__ \
  -czf - . | ssh "$HOST" "mkdir -p $DIR && tar -C $DIR -xzf - 2>/dev/null; \
  cp $DIR/deploy/qido-tennis.service /etc/systemd/system/qido-tennis.service && \
  systemctl daemon-reload && systemctl restart qido-tennis && sleep 4 && \
  systemctl is-active qido-tennis && curl -sf http://127.0.0.1:27118/api/health && echo"
