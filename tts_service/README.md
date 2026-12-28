# tts_service

自研 TTS 模块服务（独立目录，与 `dialog_brain/` 松耦合）。

- 技术方案文档：[`docs/technical_design.md`](docs/technical_design.md)
- 开源 TTS 模型选型：[`docs/open_source_models.md`](docs/open_source_models.md)
- 对接契约：实现 `TTSStream` / `TTSChunk`（见 `dialog_brain/tts.py`），输入为 `GenerationResult` 的 `OutputSegment`（已口语化文本 + `atomic` 标记）。
- 当前状态：MVP 已落地，并已接入真实 TTS 模型后端 **sherpa-onnx VITS**（Mock / sherpa_onnx 两种后端可选），已完成 WebSocket 服务端 ↔ DialogMind 端到端联调。真实自研 TTS 模型训练仍未开始。

## 已实现模块

```
tts_service/
  docs/technical_design.md   # 技术方案
  docs/open_source_models.md # 开源 TTS 模型选型
  configs/
    default.json             # 默认服务配置（mock 后端）
    sherpa_onnx.json         # 真实模型后端配置（sherpa-onnx VITS）
    lexicon_finance.json     # 金融领域发音词典示例
  scripts/
    e2e_demo.py              # TTS WebSocket 服务端 ↔ DialogMind 联调演示（mock）
    sherpa_smoke.py          # sherpa-onnx 真实模型联调（输出 WAV）
  src/tts_service/
    config.py                # 配置 dataclass / JSON / env 加载
    errors.py                # TTSServiceError / TTSConfigError / TTSInputError / TTSCancelledError / TTSBackendError
    audio.py                 # 语音重采样（polyphase）、PCM16 编解码
    text_frontend.py         # 文本前端：规范化守卫（禁止二次 TN）、分句与标点停顿、发音词典
    protocol.py              # TTSAudioChunk（元数据帧 + 音频分片）
    engine.py                # TTSSession / TTSServiceEngine（逐段合成、分片、seq、final、cancel）
    backends/
      base.py                # TTSBackend Protocol
      mock.py                # MockTTSBackend（确定性静音 PCM16，按文本长度/语速分片）
      sherpa.py              # SherpaOnnxTTSBackend（真实 VITS 模型，模型缓存/线程锁/音频缓存）
    dialog_adapter.py        # InProcessTTSStream（进程内）/ RemoteTTSStream（WebSocket）
    server.py                # FastAPI：WS /v1/tts/stream、HTTP /v1/tts/synthesize、/healthz
  tests/
    test_tts_service.py      # 20 个测试
    test_sherpa_backend.py   # 10 个测试（fake 模型 + 引擎/服务/对话大脑集成）
```

## 运行

```bash
# 单元/集成测试（30 个）
python3 -m unittest discover -s tts_service/tests -v

# 服务端 ↔ 对话大脑联调（Mock 后端）
python3 tts_service/scripts/e2e_demo.py

# 真实 sherpa-onnx TTS 模型联调（输出 WAV）
pip install sherpa-onnx
python3 tts_service/scripts/sherpa_smoke.py --out /tmp/tts_demo.wav

# 启动服务（mock / sherpa_onnx）
TTS_CONFIG=tts_service/configs/default.json PYTHONPATH=tts_service/src \
  python3 -m tts_service
TTS_CONFIG=tts_service/configs/sherpa_onnx.json PYTHONPATH=tts_service/src \
  python3 -m tts_service
# 或: PYTHONPATH=tts_service/src uvicorn tts_service.server:app --port 8090
```

## 真实模型后端（sherpa-onnx VITS）

- 配置：`configs/sherpa_onnx.json`，`sherpa.model_dir` 指向本地模型目录（含 `*.onnx`、`lexicon.txt`、`tokens.txt`）；
- 示例模型（演示用）：
  ```bash
  mkdir -p ~/.cache/tts_models && cd ~/.cache/tts_models
  curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-zh_CN-xiao_ya-medium-int8.tar.bz2
  tar xjf vits-piper-zh_CN-xiao_ya-medium-int8.tar.bz2
  ```
- 模型输出采样率（如 22050Hz）经 polyphase 重采样到会话采样率（8k/16k），按 `chunk_ms` 切 PCM16 分片；
- 支持音色映射 `sherpa.voices`（voice id → speaker id）、语速、音量、模型级缓存与共享推理锁、单位文本 LRU 缓存；
- **许可注意**：示例 piper 模型 `vits-piper-zh_CN-xiao_ya` 的 MODEL_CARD 标注 Non-commercial use，仅用于本地验证；生产请替换为许可清晰的 sherpa-onnx VITS 模型或自研模型；
- 已知性能（本机 CPU）：整段 8.2s 播报生成耗时约 3.3s（RTF ≈ 0.40，含首次模型加载；首包 TTFB ≈ 2.1s，热身后明显更低），生产需预热模型并压测并发。 

## 接口

- `WS /v1/tts/stream`：
  1. 首帧配置 JSON：`{"session_id","turn_id","sample_rate","encoding","voice","speed","volume","enable_tn": false}`
     → 返回 `{"type":"ready","session_id":...,"turn_id":...}`；
  2. 逐段文本 JSON：`{"type":"segment","segment_index":0,"text":"...","atomic":false}`；
     服务端逐块返回 **JSON 元数据帧** + **二进制音频帧（PCM16 LE）**；
     元数据含 `type:"audio"`、`turn_id`、`segment_index`、`seq`、`is_final`、`atomic`、`sample_rate`、`encoding`、`audio_bytes`、`text`、`provider`；
  3. `{"type":"cancel"}` → 立即中止当前 turn 后续合成，返回 `{"type":"cancelled","turn_id":...}`；
  4. `{"type":"finish"}` → 等待当前流结束并返回 `{"type":"done","turn_id":...}` 后关闭。
- `POST /v1/tts/synthesize`：JSON 请求体 `{"text","voice","sample_rate","encoding","speed","volume"}`，
  返回 `{"audio_b64","audio_bytes","duration_ms","sample_rate","encoding","voice","chunk_count",...}`；
  `enable_tn: true` 会被拒绝（400）。
- `GET /healthz`：健康检查。
- 鉴权：配置 `auth_token`（或环境变量 `TTS_AUTH_TOKEN`）后，WS 通过 `?token=` / `Authorization: Bearer`，
  HTTP 通过 `Authorization: Bearer` 校验。

## 文本前端约束

- `GenerationResult` 文本已由 `dialog_brain.speech` 口语化（“一千一百五十元整/十二月二十五号/尾号五六七八/万分之五”），
  文本前端**不会也不允许**做数字/单位 TN（`enable_tn=true` 返回配置错误）；
- 支持句子按标点分块与停顿（逗号 120ms、句号 220ms 等可配）和金融术语发音词典（`configs/lexicon_finance.json`）。

## 接入 DialogMind

进程内：

```python
from tts_service import InProcessTTSStream, ServiceConfig
from dialog_brain import synthesize_generation

stream = InProcessTTSStream(ServiceConfig.load("tts_service/configs/default.json"))
chunks = synthesize_generation(turn.output, stream, turn_id=turn.turn_id, sample_rate=8000)
```

跨服务（WebSocket）：

```python
from tts_service import RemoteTTSStream

stream = RemoteTTSStream("ws://127.0.0.1:8090/v1/tts/stream", sample_rate=8000, voice="female_service_01")
chunks = synthesize_generation(turn.output, stream, turn_id=turn.turn_id, sample_rate=8000)
```

## 接入真实 TTS 模型

实现 `TTSBackend`（`prepare(voice, sample_rate, speed, volume)` + `synthesize_unit(text, pronunciations) -> Iterable[bytes]`），
在 `engine.default_backend_factory` 注册新 backend 即可；文本前端、分片/seq/atomic 透传、WS/HTTP 服务与 DialogMind 适配无需改动。
