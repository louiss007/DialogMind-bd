#!/usr/bin/env bash
# Deploy / start / stop all DialogMind-bd services.
#
# Usage:
#   scripts/deploy_all.sh [up|deploy|start|stop|restart|status|logs|help] [service...]
#
# Services: asr, tts, dialog_brain (alias: dialog). With no service args all
# three are targeted. Start order: asr -> tts -> dialog_brain; stop order is
# reversed. If a start fails, newly started services in this run are rolled back.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "$SCRIPT_DIR/lib/common.sh"

START_ORDER=(asr tts dialog_brain)
SERVICE_ALIAS_DIALOG="dialog_brain"

usage() {
  cat <<EOF
用法: $0 [动作] [服务...]

动作:
  up        部署并启动全部（默认）
  deploy    逐个部署校验（安装依赖 + 预检）
  start     按 asr -> tts -> dialog_brain 顺序启动；失败时回滚本次已启动服务
  stop      逆序停止
  restart   逆序停止后顺序启动
  status    查看全部服务状态（全部健康返回 0）
  logs [服务]  指定服务时跟随日志；不指定时打印各服务最近 50 行日志
  help      显示本帮助

服务: asr | tts | dialog_brain（别名 dialog）
示例:
  scripts/deploy_all.sh up
  scripts/deploy_all.sh start asr tts
  scripts/deploy_all.sh status
  scripts/deploy_all.sh logs tts
EOF
}

normalize_service() {
  case "$1" in
    asr) printf 'asr\n' ;;
    tts) printf 'tts\n' ;;
    dialog_brain|dialog|dialog-brain|brain) printf 'dialog_brain\n' ;;
    *) return 1 ;;
  esac
}

service_script() {
  case "$1" in
    asr) printf '%s\n' "$REPO_ROOT/scripts/deploy_asr.sh" ;;
    tts) printf '%s\n' "$REPO_ROOT/scripts/deploy_tts.sh" ;;
    dialog_brain) printf '%s\n' "$REPO_ROOT/scripts/deploy_dialog_brain.sh" ;;
    *) return 1 ;;
  esac
}

contains_target() {
  local wanted="$1"
  local item
  for item in "${TARGETS[@]}"; do
    [[ "$item" == "$wanted" ]] && return 0
  done
  return 1
}

ordered_targets_forward() {
  local svc
  for svc in "${START_ORDER[@]}"; do
    contains_target "$svc" && printf '%s\n' "$svc"
  done
}

ordered_targets_reverse() {
  local i
  for (( i=${#START_ORDER[@]}-1; i>=0; i-- )); do
    local svc="${START_ORDER[$i]}"
    contains_target "$svc" && printf '%s\n' "$svc"
  done
}

do_deploy() {
  local failed=0
  local svc
  while IFS= read -r svc; do
    [[ -n "$svc" ]] || continue
    log "===== deploy: $svc ====="
    if ! bash "$(service_script "$svc")" deploy; then
      warn "$svc 部署失败"
      failed=1
    fi
  done < <(ordered_targets_forward)
  if (( failed != 0 )); then
    die "部分服务部署失败，请查看上方日志"
  fi
  log "全部目标服务部署检查完成"
}

do_start() {
  local newly_started=()
  local svc
  local failed_svc=""
  while IFS= read -r svc; do
    [[ -n "$svc" ]] || continue
    log "===== start: $svc ====="
    local script
    script="$(service_script "$svc")"
    if bash "$script" status >/dev/null 2>&1; then
      if ! bash "$script" start; then
        failed_svc="$svc"
        break
      fi
      # Already running before this run: not rolled back on later failure.
      continue
    fi
    if bash "$script" start; then
      newly_started+=("$svc")
    else
      failed_svc="$svc"
      break
    fi
  done < <(ordered_targets_forward)

  if [[ -n "$failed_svc" ]]; then
    warn "启动 $failed_svc 失败，回滚本次已启动服务: ${newly_started[*]:-无}"
    local i
    for (( i=${#newly_started[@]}-1; i>=0; i-- )); do
      local rollback_svc="${newly_started[$i]}"
      if ! bash "$(service_script "$rollback_svc")" stop; then
        warn "回滚停止 $rollback_svc 失败"
      fi
    done
    exit 1
  fi
  log "全部目标服务启动完成"
}

do_stop() {
  local svc
  while IFS= read -r svc; do
    [[ -n "$svc" ]] || continue
    log "===== stop: $svc ====="
    bash "$(service_script "$svc")" stop || warn "$svc 停止返回非 0"
  done < <(ordered_targets_reverse)
  log "全部目标服务已停止"
}

do_restart() {
  do_stop
  do_start
}

do_status() {
  local all_ok=0
  local svc
  while IFS= read -r svc; do
    [[ -n "$svc" ]] || continue
    printf '===== %s =====\n' "$svc"
    if bash "$(service_script "$svc")" status; then
      :
    else
      all_ok=1
    fi
  done < <(ordered_targets_forward)
  return "$all_ok"
}

do_logs() {
  local args=("$@")
  if (( ${#args[@]} == 1 )); then
    local svc
    svc="$(normalize_service "${args[0]}")" || die "未知服务: ${args[0]}"
    exec bash "$(service_script "$svc")" logs
  fi
  local svc
  while IFS= read -r svc; do
    [[ -n "$svc" ]] || continue
    local logf
    logf="$(log_file_path "$svc")"
    printf '===== %s (%s) =====\n' "$svc" "$logf"
    if [[ -f "$logf" ]]; then
      tail -n 50 "$logf"
    else
      printf '(no log yet)\n'
    fi
  done < <(ordered_targets_forward)
}

ACTION="${1:-up}"
if (( $# > 0 )); then
  shift
fi

if [[ "$ACTION" == "logs" ]]; then
  # logs may take an optional single service argument
  if (( $# > 1 )); then
    die "logs 最多接受一个服务名"
  fi
  if (( $# == 1 )); then
    normalized="$(normalize_service "$1")" || die "未知服务: $1"
    TARGETS=("$normalized")
  else
    TARGETS=("${START_ORDER[@]}")
  fi
  do_logs "$@"
  exit 0
fi

if [[ "$ACTION" == "help" || "$ACTION" == "-h" || "$ACTION" == "--help" ]]; then
  usage
  exit 0
fi

TARGETS=()
if (( $# > 0 )); then
  for raw in "$@"; do
    normalized="$(normalize_service "$raw")" || {
      printf 'ERROR: 未知服务: %s\n' "$raw" >&2
      usage >&2
      exit 2
    }
    TARGETS+=("$normalized")
  done
else
  TARGETS=("${START_ORDER[@]}")
fi

case "$ACTION" in
  up) do_deploy; do_start ;;
  deploy) do_deploy ;;
  start) do_start ;;
  stop|down) do_stop ;;
  restart) do_restart ;;
  status) do_status ;;
  logs) do_logs ;;
  *) usage >&2; exit 2 ;;
esac
