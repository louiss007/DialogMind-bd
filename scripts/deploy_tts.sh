#!/usr/bin/env bash
# Deploy / start / stop the tts_service HTTP/WebSocket service.
#
# Usage:
#   scripts/deploy_tts.sh [up|deploy|start|stop|restart|status|logs|run|help]
#
# Default action: up (deploy + start).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "$SCRIPT_DIR/lib/common.sh"

SERVICE="tts"
TTS_CONFIG="${TTS_CONFIG:-$REPO_ROOT/tts_service/configs/default.json}"
case "$TTS_CONFIG" in
  /*) ;;
  *) TTS_CONFIG="$PWD/$TTS_CONFIG" ;;
esac
export TTS_CONFIG
export TTS_HOST="${TTS_HOST:-0.0.0.0}"
export TTS_PORT="${TTS_PORT:-8090}"
export PYTHONPATH="$REPO_ROOT/tts_service/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

REQ_FILE="$REPO_ROOT/tts_service/requirements.txt"
HEALTH_URL="$(http_base_url "$TTS_HOST" "$TTS_PORT")/healthz"
LOG_FILE="$(log_file_path "$SERVICE")"
START_TIMEOUT="${START_TIMEOUT:-30}"
COSYVOICE_VENV_PYTHON="${COSYVOICE_VENV_PYTHON:-$HOME/.cache/tts_models/cosyvoice_venv/bin/python}"
PY=""

usage() {
  cat <<EOF
用法: $0 [动作]

动作:
  up        部署（安装依赖+校验）并启动（默认）
  deploy    安装 requirements.txt 依赖并校验配置/后端依赖
  start     后台启动服务（日志: runtime/logs/tts.log）
  stop      停止服务
  restart   重启服务
  status    查看进程与 /healthz 状态
  logs      跟随日志
  run       前台运行（便于 systemd/docker/调试）
  help      显示本帮助

环境变量:
  TTS_PYTHON     Python 解释器；未设置时 cosyvoice 后端自动优先使用
                 ~/.cache/tts_models/cosyvoice_venv/bin/python
  TTS_CONFIG     配置文件，默认 tts_service/configs/default.json
  TTS_BACKEND    覆盖配置中的 backend（mock|sherpa_onnx|cosyvoice）
  TTS_HOST       监听地址，默认 0.0.0.0
  TTS_PORT       监听端口，默认 8090
  TTS_AUTH_TOKEN 可选 Bearer token
  TTS_SHERPA_MODEL_DIR / TTS_COSYVOICE_REPO_DIR / TTS_COSYVOICE_MODEL_DIR 可选覆盖
  SKIP_INSTALL   =1 时 deploy 跳过 pip install
  START_TIMEOUT  健康检查等待秒数，默认 30
  RUNTIME_DIR    运行目录，默认 runtime
  HEALTH_HOST    健康检查使用的主机名（默认按 TTS_HOST 转换 127.0.0.1）
EOF
}

detect_python() {
  if [[ -n "${TTS_PYTHON:-}" ]]; then
    printf '%s\n' "$TTS_PYTHON"
    return 0
  fi
  local backend="${TTS_BACKEND:-}"
  if [[ -z "$backend" && -f "$TTS_CONFIG" ]]; then
    backend="$(
      python3 - "$TTS_CONFIG" <<'PY' 2>/dev/null || true
import json
import sys
try:
    print(json.load(open(sys.argv[1], encoding="utf-8")).get("backend", ""))
except Exception:
    print("")
PY
    )"
  fi
  case "$backend" in
    cosyvoice|cosyvoice2)
      if [[ -x "$COSYVOICE_VENV_PYTHON" ]]; then
        printf '%s\n' "$COSYVOICE_VENV_PYTHON"
        return 0
      fi
      ;;
  esac
  printf 'python3\n'
}

resolve_py() {
  PY="$(resolve_python "$(detect_python)")"
}

preflight() {
  resolve_py
  require_file "$TTS_CONFIG" "TTS 配置"
  validate_json_file "$PY" "$TTS_CONFIG"
  log "检查 tts_service（python=$PY，$("$PY" --version 2>&1)，config=$TTS_CONFIG）..."
  "$PY" - "$TTS_CONFIG" <<'PY' || die "TTS 预检失败（见上方提示）；可先执行 $0 deploy 安装依赖"
import importlib.util
import json
import os
import sys

cfg = json.load(open(sys.argv[1], encoding="utf-8"))
backend = os.environ.get("TTS_BACKEND") or cfg.get("backend", "mock")

missing = [m for m in ("numpy", "fastapi", "uvicorn") if importlib.util.find_spec(m) is None]
if missing:
    print(f"ERROR: 缺少 TTS 基础依赖: {', '.join(missing)}", file=sys.stderr)
    sys.exit(1)
if backend not in ("mock", "sherpa_onnx", "cosyvoice", "cosyvoice2"):
    print(f"ERROR: 未知 TTS backend: {backend!r}", file=sys.stderr)
    sys.exit(1)

if backend == "sherpa_onnx":
    if importlib.util.find_spec("sherpa_onnx") is None:
        print("ERROR: backend=sherpa_onnx 需要安装 sherpa-onnx（pip install sherpa-onnx）", file=sys.stderr)
        sys.exit(1)
    scfg = cfg.get("sherpa") or {}
    model_dir = os.environ.get("TTS_SHERPA_MODEL_DIR") or scfg.get("model_dir", "")
    model_dir = os.path.expanduser(str(model_dir))
    if not model_dir or not os.path.isdir(model_dir):
        print(
            f"ERROR: sherpa model_dir 不存在: {model_dir!r}；请下载模型或设置 TTS_SHERPA_MODEL_DIR",
            file=sys.stderr,
        )
        sys.exit(1)

if backend in ("cosyvoice", "cosyvoice2"):
    for mod in ("torch", "scipy", "soundfile"):
        if importlib.util.find_spec(mod) is None:
            print(
                f"ERROR: backend={backend} 需要 {mod}；请用 CosyVoice 依赖环境并通过 TTS_PYTHON 指定",
                file=sys.stderr,
            )
            sys.exit(1)
    ccfg = cfg.get("cosyvoice") or {}
    repo_dir = os.path.expanduser(
        str(os.environ.get("TTS_COSYVOICE_REPO_DIR") or ccfg.get("repo_dir", ""))
    )
    model_dir = os.path.expanduser(
        str(os.environ.get("TTS_COSYVOICE_MODEL_DIR") or ccfg.get("model_dir", ""))
    )
    if not repo_dir or not os.path.exists(os.path.join(repo_dir, "cosyvoice", "cli", "cosyvoice.py")):
        print(
            f"ERROR: CosyVoice repo_dir 无效: {repo_dir!r}；请设置 TTS_COSYVOICE_REPO_DIR",
            file=sys.stderr,
        )
        sys.exit(1)
    if not os.path.exists(os.path.join(repo_dir, "third_party", "Matcha-TTS")):
        print(
            "ERROR: CosyVoice 缺少 third_party/Matcha-TTS 子模块；请执行 git submodule update --init --recursive",
            file=sys.stderr,
        )
        sys.exit(1)
    if not os.path.isdir(model_dir) or not os.path.exists(os.path.join(model_dir, "cosyvoice2.yaml")):
        print(
            f"ERROR: CosyVoice model_dir 无效: {model_dir!r}；请设置 TTS_COSYVOICE_MODEL_DIR",
            file=sys.stderr,
        )
        sys.exit(1)
    prompt_wav = str(ccfg.get("prompt_wav", ""))
    if prompt_wav:
        prompt_path = prompt_wav if os.path.isabs(prompt_wav) else os.path.join(repo_dir, prompt_wav)
        prompt_path = os.path.expanduser(prompt_path)
        if not os.path.exists(prompt_path):
            print(f"ERROR: CosyVoice prompt_wav 不存在: {prompt_path}", file=sys.stderr)
            sys.exit(1)
print(f"TTS preflight OK: backend={backend} provider={cfg.get('provider_name', 'self_hosted_tts')}")
PY
}

deploy() {
  ensure_dirs
  resolve_py
  require_file "$TTS_CONFIG" "TTS 配置"
  log "部署 tts_service: python=$PY ($("$PY" --version 2>&1)) config=$TTS_CONFIG"
  validate_json_file "$PY" "$TTS_CONFIG"
  install_requirements "$PY" "$REQ_FILE"
  preflight
  log "tts_service 部署完成。启动: $0 start"
}

start() {
  ensure_dirs
  preflight
  start_daemon "$SERVICE" "$REPO_ROOT" "$LOG_FILE" "$HEALTH_URL" \
    "$START_TIMEOUT" "$PY" -m tts_service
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
  exec "$PY" -m tts_service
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
