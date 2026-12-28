# 开源 TTS 流式模型选型与接入说明

> 适用于 `tts_service` 自研 TTS 模块服务（当前已接入 sherpa-onnx VITS 与 CosyVoice 2 两种后端，可继续替换/扩展其他模型）

## 一、先区分“流式”的含义

- **真正的流式合成**：模型逐块输出声学 token/波形，首包延迟低（多见于自回归、codec 类模型）；
- **分句/分块流式**：模型本身非自回归、单次合成一句，但按短句/意段并行或流水线合成、边合成边播（当前 `tts_service` 走的就是这条路线：`TextFrontend` 按标点切分 + 后端逐句合成 + 分片输出）。

## 二、候选开源 TTS 模型/项目

| 项目/模型 | 流式能力 | 中文/电话场景 | 部署 | 与当前 `tts_service` 接入 | 许可/备注（务必以模型卡为准） |
|---|---|---|---|---|---|
| **sherpa-onnx 生态**（VITS/Piper、Matcha、Kokoro、ZipVoice 等） | 分块流式（配合分句+分片；部分模型支持更细粒度） | ✅ 有中文模型：`vits-melo-tts-zh_en`、`matcha-icefall-zh-baker`、`vits-zh-*`、`sherpa-onnx-zipvoice-distill-zh-en-emilia` | CPU 即可，ONNX Runtime | ⭐ 最容易：同一 runtime；当前后端只构造 VITS 配置，接入 Matcha/Kokoro/ZipVoice 需扩展 loader | 运行时 Apache-2.0；各模型许可不同（如 xiao_ya 非商用，需逐个核对） |
| **MeloTTS**（MyShell） | 分块流式（非自回归、CPU 实时） | ✅ 中英双语，速度快 | CPU/GPU | 高：sherpa-onnx 有导出模型，或直接接 PyTorch 后端 | MIT（核对模型卡） |
| **Matcha-TTS（icefall zh-baker）** | 分块流式（flow-matching，非自回归） | ✅ 中文，需配 vocoder（如 vocos） | CPU/GPU | 中高：sherpa-onnx 支持 Matcha 配置 | 代码 Apache/MIT（核对） |
| **Kokoro** | 很轻量（~82M），快速分块 | ✅ 多语种含中文（音色/中文效果按版本核对） | CPU 可实时 | 高：sherpa-onnx 支持 Kokoro 配置 | Apache-2.0（核对权重） |
| **ZipVoice / ZipVoice-distill**（k2-fsa） | 流式/分块（zero-shot 声音克隆，distill int8 约 109MB） | ✅ 中英 | CPU/GPU | 高：sherpa-onnx 已含 Zipvoice 配置；需要参考音频做 zero-shot | 核对模型/训练数据许可 |
| **CosyVoice / CosyVoice 2**（FunAudioLLM，阿里） | ✅ 原生流式（chunked flow-matching），首包延迟表现好 | ✅ 中文强，zero-shot 克隆、情感/方言 | GPU 为主（CPU 慢） | ✅ **已接入**：`backends/cosyvoice.py`（`CosyVoiceTTSBackend`，`configs/cosyvoice2.json`、`scripts/cosyvoice_smoke.py`，已用 `CosyVoice2-0.5B` 跑通 8k 流式端到端） | 仓库 Apache-2.0（核对具体权重许可） |
| **IndexTTS / IndexTTS2** | 部分支持流式/分块（按版本） | ✅ 中文 zero-shot、情感控制表现好 | GPU | 中：独立后端适配 | 核对仓库与模型许可 |
| **GPT-SoVITS** | 实时推理可做分块流式（GPU） | ✅ 中文强、few-shot 音色克隆 | GPU（CPU 较慢） | 中：包一层后端，加载参考音频 | 代码 MIT（核对权重/数据集许可） |
| **Fish Speech / OpenAudio** | 支持流式推理（需核对版本） | ✅ 中文质量高 | GPU | 中 | 权重常见非商用/限制条款，务必核对 |
| **F5-TTS** | 非自回归 flow-matching，单句合成快（非原生 token 流式） | ✅ 中英 zero-shot | GPU（CPU 慢） | 中 | 代码与权重许可分开核对（常见限制） |
| **ChatTTS** | 支持流式（chunked） | ✅ 中文对话风格 | GPU | 中 | 许可较严格（常见 AGPL/非商用组合），商用前必须核对 |
| **Spark-TTS / MegaTTS3** 等 LLM-TTS | 多为整句/流式按版本 | ✅ 中文 | GPU | 中 | 逐个核对许可与推理速度 |

## 三、针对本项目的建议

### 1. 最低成本继续用 sherpa-onnx 生态（不用换运行时）

- 先把当前 `SherpaOnnxTTSBackend` 从只支持 VITS 扩展为支持：
  - **VITS/Piper**（已支持）
  - **Matcha + vocoder**
  - **Kokoro**（轻量、快）
  - **ZipVoice-distill**（zero-shot，适合多音色/克隆）
- 优先试 `vits-melo-tts-zh_en` / `matcha-icefall-zh-baker` / `zipvoice-distill-zh-en-emilia`，重点评估：中文自然度、金额/尾号/日期读法、8k 电话输出、CPU RTF、首包延迟。sherpa-onnx 的模型清单与许可在发布页/模型卡中，商用前逐个确认。

### 2. 追求更高自然度/真流式 → CosyVoice 2（已接入）

- 中文效果与流式能力较均衡，支持 zero-shot / instruct2 / sft 音色；
- 需要 GPU，推理依赖较重（安装/显存/模型下载约 GB 级）；
- 已实现 `CosyVoiceTTSBackend`（`backends/cosyvoice.py`）：实现 `TTSBackend.synthesize_unit` 内逐块 yield 原生流式音频；`configs/cosyvoice2.json` 配置 `repo_dir/model_dir/prompt_wav/prompt_text` 与 `voices` 音色覆盖；`scripts/cosyvoice_smoke.py` 输出 8k WAV。
- 实现要点：始终传 `text_frontend=False` 禁止 CosyVoice 二次 TN；`add_zero_shot_spk` 预缓存音色特征；`StreamingResampler` 跨输出块连续重采样 24k→8k/16k；`speed != 1.0` 时退回官方非流式语速路径；内置 `soundfile` 版 `load_wav` 兼容 torchaudio≥2.9。

### 3. 需要强声音克隆/定制音色 → GPT-SoVITS / ZipVoice / CosyVoice

- 但要考虑金融合规：声音克隆需授权、合成告知、私有化数据不出域；
- 冻结音色比现场 zero-shot 克隆更稳、延迟更低，建议预训练/固定客服音色。

### 4. 不推荐直接用于实时主链路的

- **ChatTTS / Fish Speech** 等：音质或风格好，但许可限制与流式稳定性/延迟需重点验证；
- **F5-TTS**：质量好但非原生流式，需分句+流水线，且权重许可需核对；
- 纯离线大模型做实时电话播报通常首包/RTF 不达标，除非有 GPU 且做好分句预取。

## 四、接入当前 `tts_service` 的不变项

- 文本前端/规范化守卫/分句停顿/词典、引擎分片与 `seq/is_final/atomic` 透传、WS/HTTP 协议、`RemoteTTSStream`、DialogMind `TTSStream` 都无需改；
- 只需新增一个 `TTSBackend`（`prepare` + `synthesize_unit`）并在 `engine.default_backend_factory` 注册；
- 若选用真 token 流式模型（如 CosyVoice），可在后端内部做流式解码并 yield 分片；上层 `TTSSession` 已按生成器逐块消费，无需改动。

## 五、后续工作

- CosyVoice 2 已接入并跑通 8k 流式端到端；仍需补充金融发音评测集（金额/费率/尾号/日期）、确认 `CosyVoice2-0.5B` 权重与参考音色的商用许可、预热模型池与尝试 `load_jit`/`fp16`/TRT 降低首包延迟；
- 其他模型（sherpa-onnx 生态扩展、MeloTTS、Matcha、ZipVoice 等）可沿用同一 `TTSBackend` 接口按需接入并对比延迟/自然度/许可。
