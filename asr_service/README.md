# asr_service

自研 ASR 模块服务（独立目录，与 `dialog_brain/` 松耦合，通过 `DialogMindASRStream` 对接）。

- 技术方案文档：[`docs/technical_design.md`](docs/technical_design.md)
- 开源流式模型选型：[`docs/open_source_models.md`](docs/open_source_models.md)
- 对接契约：实现 `ASRStream` / `ASRResult`（见 `dialog_brain/asr.py`），只向对话大脑输出 final 结果。
- 当前状态：MVP 已落地，已接入 **FunASR `paraformer-zh-streaming`** 真实流式模型，并已通过 `RemoteASRStream` 完成 **WebSocket 服务端 ↔ DialogMind 对话大脑** 联调。真实自研模型训练仍未开始。

## 已实现模块

```
asr_service/
  docs/technical_design.md   # 技术方案
  docs/open_source_models.md # 开源流式模型选型
  configs/
    default.json             # 默认服务配置（scripted 后端演示脚本）
    funasr.json              # FunASR paraformer-zh-streaming 配置
    hotwords_finance.txt     # 金融领域热词示例
  scripts/
    demo_stream.py           # 流式识别演示（scripted + 合成音频）
    funasr_smoke.py          # FunASR 真实模型冒烟（需 pip install funasr）
    e2e_demo.py              # ASR WebSocket 服务端 ↔ DialogMind 联调（--tts 用真实模型）
  src/asr_service/
    config.py                # 配置 dataclass / JSON / env 加载
    audio.py                 # PCM16 编解码、线性重采样
    features.py              # 流式 Fbank 特征（numpy）
    vad.py                   # 能量 VAD + 静音判停（min_speech/min_silence/max_length）
    decoder.py               # CTC greedy 解码 + 置信度
    calibration.py           # 置信度温度校准 + ECE
    postprocess.py           # 文本归一化 + 可选 ITN（金额/尾号/日期）
    protocol.py              # RecognitionResult 协议 + 转 DialogMind ASRResult
    engine.py                # ASRSession / ASREngine（VAD→特征/原始音频→后端→后处理）
    backends/
      base.py                # StreamingBackend / RawAudioStreamingBackend Protocol
      scripted.py            # 确定性脚本后端（测试/演示/离线评测）
      onnx_ctc.py            # ONNX Runtime 流式 CTC 后端（stateless chunk 模型包装）
      funasr.py              # FunASR paraformer-zh-streaming 适配器（原始音频入口）
    dialog_adapter.py        # DialogMindASRStream（进程内）/ RemoteASRStream（WebSocket）
    server.py                # FastAPI：WS /v1/asr/stream、HTTP /v1/asr/transcribe、/healthz
  tests/
    test_asr_service.py      # 24 个测试
    test_funasr_backend.py   # 8 个测试（mock 模型 + 引擎/DialogMind 集成）
    test_remote_integration.py # 2 个测试（真实 uvicorn + WebSocket 客户端 + 对话大脑）
```

## 运行

```bash
# 单元/集成测试（34 个）
python3 -m unittest discover -s asr_service/tests -v

# 流式识别演示（scripted 后端 + 合成音频）
python3 asr_service/scripts/demo_stream.py

# FunASR 真实模型冒烟（首次会自动下载 ~840MB 模型到 ModelScope 缓存）
pip install funasr
python3 asr_service/scripts/funasr_smoke.py [可选 16k wav 路径]

# 服务端 ↔ 对话大脑 联调演示
python3 asr_service/scripts/e2e_demo.py          # scripted 后端，确定性 2 轮
python3 asr_service/scripts/e2e_demo.py --tts    # macOS TTS + FunASR 真实模型 2 轮

# 启动服务（FunASR 后端；scripted 用 configs/default.json）
ASR_CONFIG=asr_service/configs/funasr.json PYTHONPATH=asr_service/src \
  python3 -m asr_service
# 或: PYTHONPATH=asr_service/src uvicorn asr_service.server:app --port 8080
```

### 接口

- `WS /v1/asr/stream`：先发配置 JSON（`session_id`、`sample_rate`、`hotwords`、`enable_itn`…），
  返回 `{"type":"ready","session_id":...}`；再发二进制 PCM16 音频帧，服务返回该帧触发的
  `partial`/`final` JSON，并以 `{"type":"ack"}` 标记本帧结果结束；发 `{"type":"eos"}` 结束并 flush。
- `POST /v1/asr/transcribe`：请求体为整段 PCM16 字节流，返回 final 结果列表。
- `GET /healthz`：健康检查。
- 鉴权：配置 `auth_token`（或环境变量 `ASR_AUTH_TOKEN`）后，WS 通过 `?token=` 或
  `Authorization: Bearer`，HTTP 通过 `Authorization: Bearer` 校验。

### 接入 DialogMind

进程内：

```python
from asr_service import DialogMindASRStream, ServiceConfig

stream = DialogMindASRStream(ServiceConfig.load("asr_service/configs/default.json"))
turns = orchestrator.consume_asr_stream(stream, audio_chunks)
```

跨服务（WebSocket，联调 / 生产客户端）：

```python
from asr_service import RemoteASRStream

stream = RemoteASRStream(
    "ws://127.0.0.1:8080/v1/asr/stream",
    sample_rate=8000,
    hotwords=["尾号", "账单", "挂失", "额度", "退款", "订单号"],
    token=os.environ.get("ASR_AUTH_TOKEN"),
)
turns = orchestrator.consume_asr_stream(stream, audio_chunks)
```

`RemoteASRStream` 使用同步 websockets 客户端，把服务端 `partial/final` 消息转成
`dialog_brain.asr.ASRResult`，可直接驱动 `Orchestrator.consume_asr_stream()`；
`asr_service/scripts/e2e_demo.py` 就是完整联调示例。

## FunASR 后端说明

- 模型：`paraformer-zh-streaming`（ModelScope `iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online`）；
- 输入：引擎将 20ms 原始音频帧交给 `FunASRBackend`（`requires_raw_audio = True`），后端按会话采样率重采样到 16k，并按官方公式 `chunk_size[1] * 960` 攒 chunk 调用 `model.generate(cache=..., is_final=...)`；
- 输出：FunASR 每块返回**增量文本**，后端负责累加（同时兼容累计式输出）；partial 粒度受 `chunk_size` 控制（默认 `[0, 10, 5]` ≈ 600ms）；
- 置信度：FunASR 流式结果不返回句级置信度，当前使用 `funasr.default_confidence`（默认 0.85）；如需校准需从模型导出 token 得分，再接入 `ConfidenceCalibrator`；
- 性能：CPU 上 paraformer-large 单流 RTF 约 0.8–1.1，final flush 较慢（约 1s/句），生产建议 GPU 或更小模型；
- 模型在首次使用时按配置自动从 ModelScope 下载并缓存；`model_path` 可指向本地模型目录。

## 接入真实模型

实现 `StreamingBackend`（`reset / accept_features / finalize`）即可：

- 现有 `OnnxCTCBackend` 包装 stateless chunk 模型：配置 `onnx.model_path`、`onnx.vocab_path`、
  `input_layout`、`blank_id`；有状态的流式模型（cache 输入输出）可扩展该类的 state 管理；
- 也可新增 PyTorch / Triton 后端实现同一 Protocol。
