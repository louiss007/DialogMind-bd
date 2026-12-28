# tts_service

自研 TTS 模块服务（独立目录，与 `dialog_brain/` 松耦合）。

- 技术方案文档：[`docs/technical_design.md`](docs/technical_design.md)
- 开源 TTS 模型选型：[`docs/open_source_models.md`](docs/open_source_models.md)
- 对接契约：实现 `TTSStream` / `TTSChunk`（见 `dialog_brain/tts.py`），输入为 `GenerationResult` 的 `OutputSegment`（已口语化文本 + `atomic` 标记）。
- 当前状态：MVP 已落地，并已接入两种真实 TTS 模型后端：**sherpa-onnx VITS**（CPU 轻量）与 **CosyVoice 2**（FunAudioLLM，GPU 流式，`CosyVoice2-0.5B`）；Mock / sherpa_onnx / cosyvoice 三种后端可选，均已完成 WebSocket 服务端 ↔ DialogMind 端到端联调。真实自研 TTS 模型训练仍未开始。

## 已实现模块

```
tts_service/
  docs/technical_design.md   # 技术方案
  docs/open_source_models.md # 开源 TTS 模型选型
  configs/
    default.json             # 默认服务配置（mock 后端）
    sherpa_onnx.json         # 真实模型后端配置（sherpa-onnx VITS）
    cosyvoice2.json          # 真实模型后端配置（CosyVoice 2，GPU 流式）
    lexicon_finance.json     # 金融领域发音词典示例
  scripts/
    e2e_demo.py              # TTS WebSocket 服务端 ↔ DialogMind 联调演示（mock）
    sherpa_smoke.py          # sherpa-onnx 真实模型联调（输出 WAV）
    cosyvoice_smoke.py       # CosyVoice 2 真实模型联调（输出 WAV）
  src/tts_service/
    config.py                # 配置 dataclass / JSON / env 加载
    errors.py                # TTSServiceError / TTSConfigError / TTSInputError / TTSCancelledError / TTSBackendError
    audio.py                 # 语音重采样（polyphase + StreamingResampler 流式跨分片重采样）、PCM16 编解码
    text_frontend.py         # 文本前端：规范化守卫（禁止二次 TN）、分句与标点停顿、发音词典
    protocol.py              # TTSAudioChunk（元数据帧 + 音频分片）
    engine.py                # TTSSession / TTSServiceEngine（逐段合成、分片、seq、final、cancel）
    backends/
      base.py                # TTSBackend Protocol
      mock.py                # MockTTSBackend（确定性静音 PCM16，按文本长度/语速分片）
      sherpa.py              # SherpaOnnxTTSBackend（真实 VITS 模型，模型缓存/线程锁/音频缓存）
      cosyvoice.py           # CosyVoiceTTSBackend（CosyVoice 2 原生流式，zero_shot/instruct2/sft 音色）
    dialog_adapter.py        # InProcessTTSStream（进程内）/ RemoteTTSStream（WebSocket）
    server.py                # FastAPI：WS /v1/tts/stream、HTTP /v1/tts/synthesize、/healthz
  tests/
    test_tts_service.py      # 20 个测试
    test_sherpa_backend.py   # 10 个测试（fake 模型 + 引擎/服务/对话大脑集成）
    test_cosyvoice_backend.py # 17 个测试（fake 模型 + 流式/重采样/配置/服务/对话大脑集成）
```

## 运行

```bash
# 单元/集成测试（47 个）
python3 -m unittest discover -s tts_service/tests -v

# 服务端 ↔ 对话大脑联调（Mock 后端）
python3 tts_service/scripts/e2e_demo.py

# 真实 sherpa-onnx TTS 模型联调（输出 WAV）
pip install sherpa-onnx
python3 tts_service/scripts/sherpa_smoke.py --out /tmp/tts_demo.wav

# 真实 CosyVoice 2 模型联调（需 CosyVoice 依赖环境 + GPU，输出 WAV）
~/.cache/tts_models/cosyvoice_venv/bin/python \
  tts_service/scripts/cosyvoice_smoke.py --out /tmp/tts_cosyvoice_demo.wav

# 启动服务（mock / sherpa_onnx / cosyvoice）
TTS_CONFIG=tts_service/configs/default.json PYTHONPATH=tts_service/src \
  python3 -m tts_service
TTS_CONFIG=tts_service/configs/sherpa_onnx.json PYTHONPATH=tts_service/src \
  python3 -m tts_service
TTS_CONFIG=tts_service/configs/cosyvoice2.json PYTHONPATH=tts_service/src \
  ~/.cache/tts_models/cosyvoice_venv/bin/python -m tts_service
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

## 真实模型后端（CosyVoice 2，GPU 流式）

- 配置：`configs/cosyvoice2.json`，`backend: "cosyvoice"`（亦接受别名 `"cosyvoice2"`）。`cosyvoice.repo_dir` 指向 CosyVoice 代码仓库（含 `cosyvoice/` 与 `third_party/Matcha-TTS` 子模块），`cosyvoice.model_dir` 指向 `CosyVoice2-0.5B` 模型目录（或 ModelScope id，如 `iic/CosyVoice2-0.5B`，不存在时由 CosyVoice 触发下载）。
- 准备步骤（本机已验证路径 `~/.cache/tts_models/CosyVoice`、`~/.cache/tts_models/CosyVoice2-0.5B`）：
  ```bash
  git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git ~/.cache/tts_models/CosyVoice
  # 模型下载（只拉推理必需文件，约 3.8GB；全量约 5GB）
  python3 - <<'PY'
  import os
  from modelscope import snapshot_download
  snapshot_download('iic/CosyVoice2-0.5B',
      local_dir=os.path.expanduser('~/.cache/tts_models/CosyVoice2-0.5B'),
      allow_patterns=['cosyvoice2.yaml', 'configuration.json', 'CosyVoice-BlankEN/*',
                      'campplus.onnx', 'speech_tokenizer_v2.onnx',
                      'llm.pt', 'flow.pt', 'hift.pt'])
  PY
  # 独立 Python 环境（按 CosyVoice requirements 安装推理依赖）
  # 必备：torch/torchaudio/transformers==4.51.3/hyperpyyaml/conformer==0.3.2/
  #       diffusers==0.29.0/x-transformers/openai-whisper/tiktoken/inflect/regex/
  #       soundfile/scipy/modelscope/onnxruntime/librosa/hydra-core/lightning/wetext 等
  ```
  本机验证用的环境是 `~/.cache/tts_models/cosyvoice_venv`（以 `py311_deploy` 为 base 的 venv，补装上述依赖）。`tts_service` 主测试（47 个）仍在 `python3`（py313）下运行，不依赖 torch；只有真实 CosyVoice 推理需要该环境。
- 音色与模式（`cosyvoice.voices` 可按 voice id 覆盖顶层 `prompt_wav/prompt_text/instruct_text/mode/zero_shot_spk_id`）：
  - `zero_shot`（默认）：提供参考音频 `prompt_wav` 与其转写 `prompt_text`；首次 `prepare` 用 `add_zero_shot_spk` 预提取并缓存音色特征（~0.26s），后续逐句复用；
  - `instruct2`：提供 `prompt_wav` + `instruct_text`（如“用亲切专业的客服语气说这句话”；未带 `<|endofprompt|>` 时后端自动补齐）；
  - `sft`：使用模型内置说话人 id（`CosyVoice2-0.5B` 无内置 `spk2info`，一般走 zero_shot/instruct2）；未配置音色且无顶层 prompt 时回退顶层配置，仍不合法则报 `TTSBackendError`。
- 流式与重采样：CosyVoice 2 原生流式（`stream=True`）逐块产出音频，后端按 `chunk_ms`（默认 100ms）切 PCM16 分片；`StreamingResampler` 跨 CosyVoice 输出块保持 FIR 状态，从 24k 连续重采样到会话采样率（8k/16k），避免分块边界失真/咔哒声；支持 `volume`。注意 CosyVoice 2 流式路径不应用 `speed`，因此 `speed != 1.0` 时自动改用官方非流式语速路径。
- **禁止二次 TN**：后端始终传 `text_frontend=False`（`dialog_brain` 文本已口语化）；CosyVoice 自身 wetext/ttsfrd 前处理不会介入，即使 TTS 环境的 `wetext` 初始化失败（如 ModelScope 403）也不影响合成。
- 兼容性：`torchaudio >= 2.9` 移除原生后端并依赖 torchcodec；加载器内置基于 `soundfile` 的 `load_wav` 兼容实现，避免 `torchaudio.load(..., backend='soundfile')` 报错。
- 性能（本机 RTX 4090，`CosyVoice2-0.5B`，8k 输出，`fp16=false`）：模型首次加载+首次音色注册约 9–20s（冷启动波动）；热身后单个分句首包 ~0.86–1.16s、整体 RTF ≈ 0.27–0.55；3 分句整轮（约 10s 音频）stream 端到端 TTFB 含冷加载约 9.5–20.5s。生产需预热模型池。smoke 输出经 Whisper-base 回听：尾号五六七八/一千一百五十元整/十二月二十五号等关键实体正确。
- **许可注意**：CosyVoice 仓库代码 Apache-2.0；`iic/CosyVoice2-0.5B` 权重与参考音色（`asset/zero_shot_prompt.wav`）的商用许可须以模型卡/官方说明为准，商用前替换/确认授权音色。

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
