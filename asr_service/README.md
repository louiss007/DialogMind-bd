# asr_service

自研 ASR 模块服务（独立目录，与 `dialog_brain/` 松耦合，通过 `DialogMindASRStream` 对接）。

- 技术方案文档：[`docs/technical_design.md`](docs/technical_design.md)
- 对接契约：实现 `ASRStream` / `ASRResult`（见 `dialog_brain/asr.py`），只向对话大脑输出 final 结果。
- 当前状态：MVP 已落地（音频前端 + VAD + 解码 + 流式引擎 + WebSocket/HTTP 服务 + Scripted/ONNX CTC 后端 + DialogMind 适配器）。真实自研模型尚未训练接入。

## 已实现模块

```
asr_service/
  docs/technical_design.md   # 技术方案
  configs/
    default.json             # 默认服务配置（scripted 后端演示脚本）
    hotwords_finance.txt     # 金融领域热词示例
  scripts/
    demo_stream.py           # 流式识别演示（合成音频 → partial/final）
  src/asr_service/
    config.py                # 配置 dataclass / JSON / env 加载
    audio.py                 # PCM16 编解码、线性重采样
    features.py              # 流式 Fbank 特征（numpy）
    vad.py                   # 能量 VAD + 静音判停（min_speech/min_silence/max_length）
    decoder.py               # CTC greedy 解码 + 置信度
    calibration.py           # 置信度温度校准 + ECE
    postprocess.py           # 文本归一化 + 可选 ITN（金额/尾号/日期）
    protocol.py              # RecognitionResult 协议 + 转 DialogMind ASRResult
    engine.py                # ASRSession / ASREngine（VAD→特征→后端→后处理）
    backends/
      base.py                # StreamingBackend Protocol
      scripted.py            # 确定性脚本后端（测试/演示/离线评测）
      onnx_ctc.py            # ONNX Runtime 流式 CTC 后端（stateless chunk 模型包装）
    dialog_adapter.py        # DialogMindASRStream：ASRStream 实现（进程内）
    server.py                # FastAPI：WS /v1/asr/stream、HTTP /v1/asr/transcribe、/healthz
  tests/
    test_asr_service.py      # 24 个测试
```

## 运行

```bash
# 单元/集成测试（24 个）
python3 -m unittest discover -s asr_service/tests -v

# 流式识别演示（scripted 后端 + 合成音频）
python3 asr_service/scripts/demo_stream.py

# 启动服务（默认 scripted 后端；ASR_CONFIG 指定配置）
ASR_CONFIG=asr_service/configs/default.json PYTHONPATH=asr_service/src \
  python3 -m asr_service
# 或: PYTHONPATH=asr_service/src uvicorn asr_service.server:app --port 8080
```

### 接口

- `WS /v1/asr/stream`：先发配置 JSON（`session_id`、`sample_rate`、`hotwords`、`enable_itn`…），
  返回 `{"type":"ready","session_id":...}`；再发二进制 PCM16 音频帧，服务返回 `partial`/`final` JSON；
  发 `{"type":"eos"}` 结束并 flush。
- `POST /v1/asr/transcribe`：请求体为整段 PCM16 字节流，返回 final 结果列表。
- `GET /healthz`：健康检查。
- 鉴权：配置 `auth_token`（或环境变量 `ASR_AUTH_TOKEN`）后，WS 通过 `?token=` 或
  `Authorization: Bearer`，HTTP 通过 `Authorization: Bearer` 校验。

### 接入 DialogMind

```python
from asr_service import DialogMindASRStream, ServiceConfig

stream = DialogMindASRStream(ServiceConfig.load("asr_service/configs/default.json"))
turns = orchestrator.consume_asr_stream(stream, audio_chunks)
```

## 接入真实模型

实现 `StreamingBackend`（`reset / accept_features / finalize`）即可：

- 现有 `OnnxCTCBackend` 包装 stateless chunk 模型：配置 `onnx.model_path`、`onnx.vocab_path`、
  `input_layout`、`blank_id`；有状态的流式模型（cache 输入输出）可扩展该类的 state 管理；
- 也可新增 PyTorch / Triton 后端实现同一 Protocol。
