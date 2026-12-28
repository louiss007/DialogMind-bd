# 开源流式 ASR 模型选型与接入说明

> 适用于 `asr_service` 自研 ASR 模块服务（当前 `scripted` 占位后端可替换为开源流式模型）

## 一、候选方案对比

| 方案 | 流式 | 中文/电话场景 | 接入我们的服务 | 热词/上下文 | 备注 |
|---|---|---|---|---|---|
| **sherpa-onnx**（k2-fsa 生态） | ✅ 原生流式 | ✅ 有中文/中英双语 streaming Zipformer、streaming Paraformer；也有 8k/16k 模型 | ⭐ 最省事：现成 ONNX（含 int8）+ Python/C++/WebSocket 服务 + endpointing，可作为 runtime 包装 | ✅ 支持 hotwords 文件/上下文偏置 | 部署最轻，CPU 可实时，适合先跑通；Apache-2.0（以仓库/模型卡为准） |
| **FunASR — Paraformer-zh-streaming** | ✅ 原生流式 | ✅ 中文强，非自回归流式，速度快 | 中：用 FunASR runtime 或导出 ONNX/ONNX Runtime；需要写一个 `FunASRBackend` | ✅ 热词/上下文；配套 FSMN-VAD、标点、ITN | 中文客服场景常见选择；注意模型许可 |
| **FunASR — SenseVoice-Small** | ❌ 非流式（但很快） | ✅ 中文识别 + 情感/事件；对领域音频好 | 用作**句末 final 重打分/离线纠错**，与流式模型做级联 | 有限 | 不能出 partial；适合 hybrid |
| **WeNet**（U2/U2++ Conformer） | ✅ | ✅ 中文（WenetSpeech/AISHELL 配方） | 中：自带 ONNX/Triton 导出与运行时，需适配 backend | ✅ contextual biasing/hotword | 适合“要自己微调 + 可控”的团队；训练/部署工程较重 |
| **icefall / Zipformer 配方** | ✅ | ✅（AISHELL 等中文配方） | 较麻烦：训练框架，推理通常走 sherpa-onnx | ✅ | 预导出的模型直接用 sherpa-onnx 即可 |
| **Vosk / Kaldi** | ✅ | 一般 | 简单 | 有限 | 资源占用小，但精度/领域适配弱于前几者 |
| **Whisper / faster-whisper** | ❌ 伪流式（滑窗/分块） | 中文一般、电话场景 WER 不占优 | 不推荐做实时主识别 | 无 | 延迟高、非因果，最多做离线对比/兜底 |
| **NVIDIA NeMo FastConformer** | ✅ 有 cache-aware 流式 | 英文/多语种强，中文要选对应模型 | 重（GPU 依赖） | 部分支持 | 若已有 GPU 基础设施可评估 |

## 二、针对本项目的建议

### 首选：sherpa-onnx 的 streaming Zipformer / streaming Paraformer

理由：

- 已有导出好的 ONNX 模型和推理 runtime，不需要自己写解码器；
- 支持流式 partial、endpointing、热词；
- 在当前代码里只需新增一个 `SherpaOnnxBackend`（或直接用它自带的 WebSocket server 套在 `server.py` 之后），最快能验证真实延迟与效果。

### 次选：FunASR Paraformer-zh-streaming + SenseVoice 级联

- 流式 Paraformer 出 partial/final；
- 句末用 SenseVoice-Small 对 VAD 切出的句子做一次快速重打分/纠错（如果延迟预算允许）；
- 中文领域表现通常好于通用 Zipformer，且配套 VAD/标点/ITN 齐全。

### 需要自己微调/领域偏置：WeNet 或 FunASR 微调

- 用 AISHELL-1/2、WenetSpeech、MagicData、KeSpeech 等公开中文数据预训练/微调；
- 金融客服电话数据仍要自行采集/授权，配合热词表（`asr_service/configs/hotwords_finance.txt`）。

## 三、接入当前代码需要注意的点

1. **后端接口形态**：目前 `StreamingBackend` 接收的是我们 `features.py` 产的 Fbank 特征；而 sherpa-onnx / FunASR runtime 自带前端特征提取，通常接收原始音频帧。接这两类 runtime 时需要二选一：
   - 给 `StreamingBackend` 增加原始音频入口（如 `accept_audio(frame)` 或 `uses_raw_audio` 标志），引擎直接把 20ms PCM 帧交给后端；或
   - 导出模型并复用现有 Fbank 提取 + 自己实现解码（Transducer/Paraformer 解码比 CTC 复杂，不建议首期自研）。
2. **`OnnxCTCBackend` 的适用范围**：只适合 stateless CTC 形状 `(1,T,F)->(1,T,V)` 的 ONNX 模型；多数开源流式模型是 Transducer/Paraformer（有内部状态/decoder），建议直接用官方 runtime 包装，而不是硬塞进现有 ONNX 包装。
3. **置信度**：不同模型/运行时对句级置信度支持不一，需要从 token/帧得分聚合后再做温度校准（已有 `ConfidenceCalibrator`）以满足 DialogMind 低置信策略。
4. **采样率与电话场景**：确认模型训练采样率（8k/16k），8k 电话音频上 16k 模型可能掉点，必要时重采样或选择 8k 模型。
5. **VAD 去重**：sherpa-onnx/FunASR 自带 endpointing，接入时要么用它们的切句结果、要么用我们的 `EnergyVAD`，避免双重切句。
6. **许可与合规**：开源代码许可和模型权重许可可能不同（例如限制商用），上线前按具体模型卡核对；自研/微调模型仍走私有化部署满足数据不出域。

## 四、后续工作

选定方案后，可新增 `SherpaOnnxBackend` 或 `FunASRBackend` 适配器，并把引擎后端接口扩展为支持原始音频帧。

## 五、已选方案：FunASR Paraformer-zh-streaming（已落地）

- 新增 `asr_service/src/asr_service/backends/funasr.py`：`FunASRBackend`（`requires_raw_audio = True`）；
- 引擎支持原始音频后端：`RawAudioStreamingBackend` Protocol + `accept_audio(frame)`；
- 配置 `asr_service/configs/funasr.json`；
- 测试 `asr_service/tests/test_funasr_backend.py`（8 个，mock 模型 + 引擎/DialogMind 集成）；
- 真实模型冒烟 `asr_service/scripts/funasr_smoke.py`：已用 ModelScope `paraformer-zh-streaming` 示例音频（降采样到 8k 电话采样率再经引擎识别）验证，输出与期望文本完全一致；
- 服务端 ↔ 对话大脑联调 `asr_service/scripts/e2e_demo.py --tts`：已用 macOS TTS 合成两轮金融客服话术 → FunASR 服务端（WebSocket） → `RemoteASRStream` → `Orchestrator` 全链路验证，两轮均正确识别并完成账单播报（t1 suspended / t2 active）；
- 已知限制：FunASR 流式不返回句级置信度（使用 `default_confidence`）；CPU 上 RTF 约 0.8–1.1，final flush 约 1s/句，生产需 GPU 或更小模型。
