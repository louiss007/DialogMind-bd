#!/usr/bin/env bash
# Deploy / start / stop the asr_service HTTP/WebSocket service.
#
# Usage:
#   scripts/deploy_asr.sh [up|deploy|start|stop|restart|status|logs|run|help]
#
# Default action: up (deploy + start).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "$SCRIPT_DIR/lib/common.sh"

SERVICE="asr"
ASR_PYTHON="${ASR_PYTHON:-python3}"
ASR_CONFIG="${ASR_CONFIG:-$REPO_ROOT/asr_service/configs/default.json}"
case "$ASR_CONFIG" in
  /*) ;;
  *) ASR_CONFIG="$PWD/$ASR_CONFIG" ;;
esac
export ASR_CONFIG
export ASR_HOST="${ASR_HOST:-0.0.0.0}"
export ASR_PORT="${ASR_PORT:-8080}"
export PYTHONPATH="$REPO_ROOT/asr_service/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

REQ_FILE="$REPO_ROOT/asr_service/requirements.txt"
HEALTH_URL="$(http_base_url "$ASR_HOST" "$ASR_PORT")/healthz"
LOG_FILE="$(log_file_path "$SERVICE")"
START_TIMEOUT="${START_TIMEOUT:-30}"
PY=""

usage() {
  cat <<EOF
用法: $0 [动作]

动作:
  up        部署（安装依赖+校验）并启动（默认）
  deploy    安装 requirements.txt 依赖并校验配置/后端依赖
  start     后台启动服务（日志: runtime/logs/asr.log）
  stop      停止服务
  restart   重启服务
  status    查看进程与 /healthz 状态
  logs      跟随日志
  run       前台运行（便于 systemd/docker/调试）
  help      显示本帮助

环境变量:
  ASR_PYTHON    Python 解释器，默认 python3
  ASR_CONFIG    配置文件，默认 asr_service/configs/default.json
  ASR_BACKEND   覆盖配置中的 backend（scripted|onnx|funasr）
  ASR_HOST      监听地址，默认 0.0.0.0
  ASR_PORT      监听端口，默认 8080
  ASR_AUTH_TOKEN 可选 Bearer token
  SKIP_INSTALL  =1 时 deploy 跳过 pip install
  START_TIMEOUT 健康检查等待秒数，默认 30
  RUNTIME_DIR   运行目录，默认 runtime
  HEALTH_HOST   健康检查使用的主机名（默认按 ASR_HOST 转换 127.0.0.1）
EOF
}

resolve_py() {
  PY="$(resolve_python "$ASR_PYTHON")"
}

preflight() {
  resolve_py
  require_file "$ASR_CONFIG" "ASR 配置"
  validate_json_file "$PY" "$ASR_CONFIG"
  log "检查 asr_service（python=$PY，$("$PY" --version 2>&1)，config=$ASR_CONFIG）..."
  "$PY" - "$ASR_CONFIG" <<'PY' || die "ASR 预检失败（见上方提示）；可先执行 $0 deploy 安装依赖"
import importlib.util
import json
import os
import sys

cfg = json.load(open(sys.argv[1], encoding="utf-8"))
backend = os.environ.get("ASR_BACKEND") or cfg.get("backend", "scripted")

missing = [m for m in ("numpy", "fastapi", "uvicorn") if importlib.util.find_spec(m) is None]
if missing:
    print(f"ERROR: 缺少 ASR 基础依赖: {', '.join(missing)}", file=sys.stderr)
    sys.exit(1)
if backend == "funasr" and importlib.util.find_spec("funasr") is None:
    print("ERROR: backend=funasr 需要安装 funasr（pip install funasr）", file=sys.stderr)
    sys.exit(1)
if backend == "onnx" and importlib.util.find_spec("onnxruntime") is None:
    print("ERROR: backend=onnx 需要安装 onnxruntime", file=sys.stderr)
    sys.exit(1)
if backend not in ("scripted", "onnx", "funasr"):
    print(f"ERROR: 未知 ASR backend: {backend!r}", file=sys.stderr)
    sys.exit(1)

fcfg = cfg.get("funasr") or {}
model_path = fcfg.get("model_path")
if model_path:
    expanded = os.path.expanduser(str(model_path))
    if not os.path.exists(expanded):
        print(f"WARN: funasr.model_path 不存在（将尝试 FunASR 默认缓存/下载）: {expanded}", file=sys.stderr)
print(f"ASR preflight OK: backend={backend} provider={cfg.get('provider_name', 'self_hosted')}")
PY
}

deploy() {
  ensure_dirs
  resolve_py
  require_file "$ASR_CONFIG" "ASR 配置"
  log "部署 asr_service: python=$PY ($("$PY" --version 2>&1)) config=$ASR_CONFIG"
  validate_json_file "$PY" "$ASR_CONFIG"
  install_requirements "$PY" "$REQ_FILE"
  preflight
  log "asr_service 部署完成。启动: $0 start"
}

start() {
  ensure_dirs
  preflight
  start_daemon "$SERVICE" "$REPO_ROOT" "$LOG_FILE" "$HEALTH_URL" \
    "$START_TIMEOUT" "$PY" -m asr_service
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
  exec "$PY" -m asr_service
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
