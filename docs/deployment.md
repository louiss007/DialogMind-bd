# 服务部署与启动指南

本文档说明 DialogMind-bd 三个服务模块与整个项目的部署、启动、停止、状态检查和日志查看方式。

## 1. 服务与端口

| 服务 | 模块入口 | 默认端口 | 默认配置 | 健康检查 | 说明 |
|---|---|---|---|---|---|
| 对话大脑 | `python3 -m dialog_brain`（`dialog_brain/server.py`） | `8070` | 无（纯标准库 + 环境变量） | `GET /healthz` | 纯标准库 HTTP 服务；按 `session_id` 维护 `Orchestrator` 状态，串行处理同会话请求 |
| ASR 服务 | `python3 -m asr_service` | `8080` | `asr_service/configs/default.json`（scripted） | `GET /healthz` | FastAPI：`WS /v1/asr/stream`、`POST /v1/asr/transcribe`；生产可切 `configs/funasr.json` |
| TTS 服务 | `python3 -m tts_service` | `8090` | `tts_service/configs/default.json`（mock） | `GET /healthz` | FastAPI：`WS /v1/tts/stream`、`POST /v1/tts/synthesize`；生产可切 `sherpa_onnx.json` 或 `cosyvoice2.json` |

> 默认配置使用 scripted/mock 后端，便于无模型环境验证部署链路；真实模型通过 `ASR_CONFIG` / `TTS_CONFIG` 切换，预检会检查对应后端依赖与模型路径。

## 2. 脚本一览

```
scripts/
  lib/common.sh             # 公共函数（pid/日志/健康检查/依赖安装）
  deploy_dialog_brain.sh    # 对话大脑服务部署与启停
  deploy_asr.sh             # ASR 服务部署与启停
  deploy_tts.sh             # TTS 服务部署与启停
  deploy_all.sh             # 整个项目总部署与启停
```

每个模块脚本都支持相同动作：

| 动作 | 说明 |
|---|---|
| `up`（默认） | 部署（安装依赖/预检）并后台启动 |
| `deploy` | 安装 requirements（对话大脑无需安装）+ 配置/后端依赖/模型路径预检 |
| `start` | 后台启动（使用已部署环境，不安装依赖） |
| `stop` / `down` | 停止服务（SIGTERM，超时后 SIGKILL） |
| `restart` | 停止后重新启动 |
| `status` | 检查 pid 与 `/healthz`（健康返回 0，否则返回非 0） |
| `logs` | 跟随查看日志（`tail -n 100 -f`） |
| `run` | 前台运行（适合 systemd/docker/调试） |
| `help` | 显示帮助 |

## 3. 快速开始

### 3.1 启动全部服务

```bash
# 部署检查 + 启动 asr -> tts -> dialog_brain
scripts/deploy_all.sh up

# 查看状态（全部健康返回 0）
scripts/deploy_all.sh status

# 查看最近日志（不指定服务打印各服务最近 50 行；指定服务则跟随）
scripts/deploy_all.sh logs
scripts/deploy_all.sh logs tts

# 停止全部（逆序：dialog_brain -> tts -> asr）
scripts/deploy_all.sh stop
```

总脚本支持指定部分服务：

```bash
scripts/deploy_all.sh up asr tts
scripts/deploy_all.sh start dialog_brain
scripts/deploy_all.sh status asr tts
```

启动失败回滚：总脚本按 `asr → tts → dialog_brain` 顺序启动；若某个服务启动失败，会自动停止**本次运行中已经新启动**的服务（不会停止运行前就已存在的服务）并返回非 0。

### 3.2 单独部署/启动各模块

```bash
# 对话大脑（纯标准库，无需 pip 安装）
scripts/deploy_dialog_brain.sh up
scripts/deploy_dialog_brain.sh status
scripts/deploy_dialog_brain.sh logs

# ASR 服务（默认 scripted 后端）
scripts/deploy_asr.sh up

# ASR 服务（FunASR 真实模型；需 Python 环境已安装 funasr）
ASR_CONFIG=asr_service/configs/funasr.json scripts/deploy_asr.sh up

# TTS 服务（默认 mock 后端）
scripts/deploy_tts.sh up

# TTS 服务（sherpa-onnx 真实模型，需 sherpa-onnx 与模型目录）
TTS_CONFIG=tts_service/configs/sherpa_onnx.json scripts/deploy_tts.sh up

# TTS 服务（CosyVoice 2，自动优先使用独立 venv 的 Python）
TTS_CONFIG=tts_service/configs/cosyvoice2.json scripts/deploy_tts.sh up
```

### 3.3 常用环境变量

| 变量 | 适用 | 默认值 | 说明 |
|---|---|---|---|
| `ASR_CONFIG` | asr | `asr_service/configs/default.json` | ASR 配置文件 |
| `ASR_PYTHON` | asr | `python3` | ASR 服务 Python 解释器 |
| `ASR_HOST` / `ASR_PORT` | asr | `0.0.0.0` / `8080` | 监听地址与端口 |
| `ASR_AUTH_TOKEN` | asr | 空 | 可选 Bearer token |
| `TTS_CONFIG` | tts | `tts_service/configs/default.json` | TTS 配置文件 |
| `TTS_PYTHON` | tts | 自动（cosyvoice 后端优先 `~/.cache/tts_models/cosyvoice_venv/bin/python`，否则 `python3`） | TTS 服务 Python 解释器 |
| `TTS_HOST` / `TTS_PORT` | tts | `0.0.0.0` / `8090` | 监听地址与端口 |
| `TTS_AUTH_TOKEN` | tts | 空 | 可选 Bearer token |
| `TTS_SHERPA_MODEL_DIR` / `TTS_COSYVOICE_REPO_DIR` / `TTS_COSYVOICE_MODEL_DIR` | tts | 配置文件值 | 覆盖模型/仓库路径 |
| `DIALOG_PYTHON` | dialog_brain | `python3` | 对话大脑 Python 解释器 |
| `DIALOG_HOST` / `DIALOG_PORT` | dialog_brain | `0.0.0.0` / `8070` | 监听地址与端口 |
| `DIALOG_AUTH_LEVEL` | dialog_brain | `L1` | `L0` / `L1` / `L2` |
| `DIALOG_ASR_CONFIDENCE` | dialog_brain | `0.91` | 传给理解层的默认 ASR 置信度 |
| `DIALOG_MAX_SESSIONS` | dialog_brain | `100` | 会话容量（LRU） |
| `DIALOG_AUTH_TOKEN` | dialog_brain | 空 | 可选 Bearer token（`POST /v1/dialog/turn`） |
| `SKIP_INSTALL` | 全部 | `0` | `=1` 时 `deploy` 跳过 `pip install` |
| `PIP_INDEX_URL` | 全部 | pip 配置 | `pip install` 使用的源（如 `https://pypi.org/simple`） |
| `START_TIMEOUT` | 全部 | `30` | 启动后等待 `/healthz` 的秒数 |
| `RUNTIME_DIR` | 全部 | `runtime/` | pid/日志目录；默认 `runtime/pids`、`runtime/logs` |
| `HEALTH_HOST` | 全部 | 按绑定地址转换（`0.0.0.0` → `127.0.0.1`） | 健康检查使用的主机名 |

## 4. 运行目录与日志

- pid 文件：`runtime/pids/{asr,tts,dialog_brain}.pid`
- 日志文件：`runtime/logs/{asr,tts,dialog_brain}.log`（默认追加写入）
- `runtime/` 已在 `.gitignore` 中忽略
- 前台模式：`scripts/deploy_asr.sh run`（同样会先做 preflight）

## 5. 对话大脑服务接口

`dialog_brain/server.py` 使用标准库 `http.server.ThreadingHTTPServer` 实现：

- `GET /healthz`

  ```json
  {"status":"ok","service":"dialog_brain","auth_level":"L1","active_sessions":0,"turns_handled":0}
  ```

- `POST /v1/dialog/turn`

  请求体：

  ```json
  {"session_id": "call-001", "turn_id": "t1", "text": "查一下尾号五六七八那张卡本期账单"}
  ```

  - `text` 必填且非空；`session_id` 缺省为 `"default"`；`turn_id` 可选（不传由编排器自动编号）。
  - 同一 `session_id` 保留状态与任务栈，并使用会话锁串行执行；不同会话互不影响。
  - 如设置 `DIALOG_AUTH_TOKEN`，需携带 `Authorization: Bearer <token>`。

  响应示例：

  ```json
  {
    "session_id": "call-001",
    "turn_id": "t1",
    "action": {"action": "answer", "intent": "query_bill"},
    "output": {
      "segments": [
        {"text": "尾号五六七八这张卡，", "atomic": false},
        {"text": "本期应还一千一百五十元整，", "atomic": true},
        {"text": "最后还款日是十二月二十五号。", "atomic": false}
      ],
      "fact_bindings": {"一千一百五十元整": "t2.result.bill_amount"}
    },
    "state_version": 3,
    "latency_ms": 1.2,
    "trace": ["..."]
  }
  ```

  `output` 可直接交给 TTS 服务/`PlaybackController` 合成播放。

调用示例：

```bash
curl -fsS -X POST http://127.0.0.1:8070/v1/dialog/turn \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"demo","turn_id":"t1","text":"查一下尾号五六七八那张卡本期账单"}'
```

## 6. 预检内容

各脚本 `deploy` / `start` 会执行预检，尽早暴露配置问题：

- **dialog_brain**：Python 可执行、`dialog_brain.server` 可导入、`DIALOG_AUTH_LEVEL` 合法；
- **asr_service**：JSON 配置合法、`numpy/fastapi/uvicorn` 已安装；`backend=funasr` 检查 `funasr`，`backend=onnx` 检查 `onnxruntime`；
- **tts_service**：JSON 配置合法、`numpy/fastapi/uvicorn` 已安装；
  - `backend=sherpa_onnx`：检查 `sherpa_onnx` 与 `sherpa.model_dir` 存在；
  - `backend=cosyvoice/cosyvoice2`：检查 `torch/scipy/soundfile`、`cosyvoice.repo_dir`（含 `cosyvoice/cli/cosyvoice.py` 与 `third_party/Matcha-TTS`）、`cosyvoice.model_dir`（含 `cosyvoice2.yaml`）与 `prompt_wav`。

> 预检失败会返回非 0 并打印明确提示；补齐依赖/模型后重新执行 `deploy` 或 `up` 即可。

## 7. 生产部署建议

- 使用独立虚拟环境/conda 解释器（通过 `*_PYTHON` 指定），避免污染系统 Python；CosyVoice 2 使用其独立环境（`COSYVOICE_VENV_PYTHON` 可覆盖自动探测路径）。
- 生产将 `ASR_CONFIG` / `TTS_CONFIG` 指向真实模型配置（FunASR、sherpa-onnx 或 CosyVoice 2），并配置鉴权 token、日志落盘/轮转和进程守护（systemd/supervisor）。
- 前台模式示例（systemd 可直接使用 `run`）：

  ```ini
  [Service]
  WorkingDirectory=/path/to/DialogMind-bd
  ExecStart=/path/to/DialogMind-bd/scripts/deploy_all.sh up
  ExecStop=/path/to/DialogMind-bd/scripts/deploy_all.sh stop
  Restart=on-failure
  ```

  或分别用各模块的 `run` 前台运行，由 systemd 管理单服务。
- 端口、token、模型路径通过环境变量或部署平台密钥管理注入，不要写入仓库。
- 服务日志包含访问/启动信息；生产建议接入日志轮转与监控（`/healthz` 探活）。
