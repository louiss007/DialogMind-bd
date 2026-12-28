#!/usr/bin/env bash
# Deploy / start / stop the dialog_brain HTTP service.
#
# Usage:
#   scripts/deploy_dialog_brain.sh [up|deploy|start|stop|restart|status|logs|run|help]
#
# Default action: up (deploy + start). dialog_brain is pure standard library.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "$SCRIPT_DIR/lib/common.sh"

SERVICE="dialog_brain"
DIALOG_PYTHON="${DIALOG_PYTHON:-python3}"
export DIALOG_HOST="${DIALOG_HOST:-0.0.0.0}"
export DIALOG_PORT="${DIALOG_PORT:-8070}"
export DIALOG_AUTH_LEVEL="${DIALOG_AUTH_LEVEL:-L1}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

HEALTH_URL="$(http_base_url "$DIALOG_HOST" "$DIALOG_PORT")/healthz"
LOG_FILE="$(log_file_path "$SERVICE")"
START_TIMEOUT="${START_TIMEOUT:-30}"
PY=""

usage() {
  cat <<EOF
用法: $0 [动作]

动作:
  up        部署检查并启动（默认）
  deploy    校验 Python/代码/配置（纯标准库，无需 pip 安装）
  start     后台启动服务（日志: runtime/logs/dialog_brain.log）
  stop      停止服务
  restart   重启服务
  status    查看进程与 /healthz 状态
  logs      跟随日志
  run       前台运行（便于 systemd/docker/调试）
  help      显示本帮助

环境变量:
  DIALOG_PYTHON        Python 解释器，默认 python3
  DIALOG_HOST          监听地址，默认 0.0.0.0
  DIALOG_PORT          监听端口，默认 8070
  DIALOG_AUTH_LEVEL    L0|L1|L2，默认 L1
  DIALOG_ASR_CONFIDENCE 默认 ASR 置信度，默认 0.91
  DIALOG_MAX_SESSIONS  最大会话数（LRU），默认 100
  DIALOG_AUTH_TOKEN    可选 Bearer token（POST /v1/dialog/turn 鉴权）
  START_TIMEOUT        健康检查等待秒数，默认 30
  RUNTIME_DIR          运行目录，默认 runtime
  HEALTH_HOST          健康检查使用的主机名（默认按 DIALOG_HOST 转换 127.0.0.1）
EOF
}

resolve_py() {
  PY="$(resolve_python "$DIALOG_PYTHON")"
}

preflight() {
  resolve_py
  require_file "$REPO_ROOT/dialog_brain/server.py" "dialog_brain 服务模块"
  log "检查 dialog_brain 服务（python=$PY，$("$PY" --version 2>&1)）..."
  "$PY" - <<'PY' || die "dialog_brain 预检失败"
import sys
sys.path.insert(0, ".")
from dialog_brain.server import DialogService
svc = DialogService(auth_level=__import__("os").environ.get("DIALOG_AUTH_LEVEL", "L1"))
print(
    f"dialog_brain preflight OK: auth_level={svc.auth_level} "
    f"max_sessions={svc.max_sessions}"
)
PY
}

deploy() {
  ensure_dirs
  log "部署 dialog_brain 服务（纯标准库，无需安装依赖）"
  preflight
  log "dialog_brain 部署检查完成。启动: $0 start"
}

start() {
  ensure_dirs
  preflight
  start_daemon "$SERVICE" "$REPO_ROOT" "$LOG_FILE" "$HEALTH_URL" \
    "$START_TIMEOUT" "$PY" -m dialog_brain
}

stop() {
  stop_daemon "$SERVICE"
}

restart() {
  stop
  start
}

status() {
  daemon_status "$SERVICE" "$HEALTH_URL"
}

logs() {
  tail_service_logs "$SERVICE"
}

run() {
  preflight
  cd "$REPO_ROOT"
  exec "$PY" -m dialog_brain
}

case "${1:-up}" in
  up) deploy; start ;;
  deploy) deploy ;;
  start) start ;;
  stop|down) stop ;;
  restart) restart ;;
  status) status ;;
  logs) logs ;;
  run) run ;;
  help|-h|--help) usage ;;
  *) usage >&2; exit 2 ;;
esac
