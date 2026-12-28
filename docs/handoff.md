# DialogMind-bd 项目交接文档

> 更新时间：2026-12-28
> 分支：`dev_zhengfu_20261222`（HEAD `d61493d`，已推送 CosyVoice 2 与 AEC 准备文档）
> 注意：播放控制器提交、服务部署脚本与对话大脑 HTTP 服务改动当前为工作区未提交/后续提交状态。

---

## 1. 项目目标与总体结构

项目由三部分构成，彼此松耦合：

```
DialogMind-bd/
├── dialog_brain/        # 四层对话大脑（纯标准库）
├── asr_service/         # 自研 ASR 服务（独立目录，src layout）
├── tts_service/         # 自研 TTS 服务（独立目录，src layout）
├── docs/                # 总体方案/契约/接入指南/部署指南/本交接文档
├── scripts/             # 服务部署与启动脚本（deploy_asr/tts/dialog_brain/all.sh）
├── demo.py / eval_demo.py / llm_demo.py / asr_demo.py / tts_demo.py / playback_demo.py
├── tests/               # dialog_brain 测试（87 个）
```

### 1.1 `dialog_brain` 四层架构
1. **①理解层** `nlu.py`：L1 规则 / L2 小模型 Protocol / L3 LLM Protocol（DeepSeek 适配）；ASR 修复（等长替换）、槽位 span 回填校验防幻觉、指代从状态摘要解析、ambiguity 显式声明。
2. **②状态层** `state_layer.py`：纯函数 `apply()`、无模型；任务栈 push/suspend/resume/close；槽位挂任务；`subject` 一等字段；4 条不变量；事件溯源 `replay()`；工具结果乐观锁 `apply_tool_result()`（`task_id` + `dispatched_version` 不匹配即丢弃）；鉴权门禁。
3. **③决策层** `decision.py`：风险合规规则一票否决 → 鉴权 → 重试上限 → 已有工具结果直接回答 → 缺失槽位澄清（信息增益排序）→ 候选动作枚举 → 快/慢路径（`FAST_PATH_INTENTS`），慢路径 LLM 只能从枚举候选中选择。
4. **④生成层** `generation.py` + `speech.py`：模板优先、LLM 兜底；事实池只含口语化字段；自研读法（金额元角分/整/零、万分之、日期、尾号）；分句 `atomic` 标记；`fact_bindings`；代码断言（事实/主体/合规词/长度/绑定）；失败 fail-closed 转人工。

### 1.2 编排与契约
- `orchestrator.py`：`handle_turn(text, turn_id, asr=ASRResult)`；`handle_asr_result()`（只处理 final）；`consume_asr_stream(stream, chunks)`；逐层 trace 与耗时。
- 输入契约 `asr.py`：`ASRResult`、`ASRStream`、`MockASR`。
- 输出契约 `tts.py`：`TTSChunk`、`TTSStream`、`MockTTS`、`synthesize_generation()`、`chunks_to_pcm()`。
- 对话大脑服务 `server.py`：纯标准库 HTTP 服务（`python3 -m dialog_brain` 默认 `0.0.0.0:8070`）；`GET /healthz`、`POST /v1/dialog/turn`（按 `session_id` 维护 `Orchestrator` 并串行处理同会话请求，可选 `DIALOG_AUTH_TOKEN`）。
- 播放控制 `playback.py`：`PlaybackController` 按 `turn_id/segment_index/atomic` 播放，`atomic=true` 插话延迟到该句 `is_final` 后停止、`atomic=false` 在 chunk 边界停止；停止时调用 `TTSStream.cancel()`、丢弃后续分片、记录 `PlaybackPosition` 审计信息。`EchoCoordinator` 提供 `aec`（播放参考信号进外部 AEC + mic 清洗 + ASR partial/final 触发 barge-in）、`half_duplex`（播放中及 `echo_tail_ms` 内静音门控）、`passthrough` 三模式，支持 `reference_callback` 与 `route_mic_frame()`。
- 策略表 `contracts.py`：必填槽位、意图→工具、鉴权等级、信息增益、推断默认值、接受阈值、快路径等。

### 1.3 DeepSeek LLM 集成
- `llm.py`：标准库 `urllib` 调 DeepSeek `/chat/completions`（默认 `deepseek-flash`，JSON mode，`thinking=disabled`）。
  - `DeepSeekUnderstander`：槽位 span 确定性锚定回原话，找不到则交层①丢弃；
  - `DeepSeekPlanner`：慢路径只可选枚举候选；
  - `DeepSeekGenerator`：只看口语化 fact_pool，输出仍走层④断言；
  - 环境变量：`DEEPSEEK_API_KEY`（本机已配置，不入库）、可选 `DEEPSEEK_BASE_URL / DEEPSEEK_MODEL`。
- `llm_demo.py`：真实 API 冒烟。

---

## 2. `asr_service`（自研 ASR 服务）

- 文档：`asr_service/docs/technical_design.md`、`open_source_models.md`、`asr_service/README.md`
- 模块（`asr_service/src/asr_service/`）：
  - `config.py`、`audio.py`、`features.py`（Fbank）、`vad.py`（能量 VAD + endpointing）、`decoder.py`（CTC greedy）、`calibration.py`（温度校准 + ECE）、`postprocess.py`（归一化 + 可选 ITN）、`protocol.py`
  - `engine.py`：`ASRSession` / `ASREngine`（VAD 切句 → 特征或原始音频 → 后端 → 后处理 → partial/final）
  - 后端：`backends/scripted.py`（脚本回放）、`backends/onnx_ctc.py`（stateless CTC ONNX 包装）、`backends/funasr.py`（真实流式模型适配，`requires_raw_audio=True`，16k 重采样，chunk_size `[0,10,5]`，增量文本累加，final flush）
  - `dialog_adapter.py`：`DialogMindASRStream`（进程内）、`RemoteASRStream`（WebSocket 同步客户端）
  - `server.py`：FastAPI，`WS /v1/asr/stream`（配置→ready、二进制音频→partial/final+`ack`、`eos`），`POST /v1/asr/transcribe`，`GET /healthz`，Bearer token
- 已验证真实模型：FunASR `paraformer-zh-streaming`（`funasr 1.5.0`，ModelScope 缓存
  `~/.cache/modelscope/hub/models/iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online`，约 840MB）。
- 联调：`asr_service/scripts/e2e_demo.py --tts`（macOS `say Tingting` → ASR 服务 → `RemoteASRStream` → DialogMind）本地跑通两轮账单对话；CPU 上 FunASR RTF 约 0.8–1.1，置信度为 `default_confidence=0.85` 占位（模型不返回句级置信度）。
- 测试：`asr_service/tests/` 共 **34 个**（`test_asr_service.py` 24、`test_funasr_backend.py` 8、`test_remote_integration.py` 2）。

---

## 3. `tts_service`（自研 TTS 服务）

- 文档：`tts_service/docs/technical_design.md`、`open_source_models.md`、`tts_service/README.md`
- 模块（`tts_service/src/tts_service/`）：
  - `config.py`（`ServiceConfig / MockBackendConfig / SherpaOnnxConfig / CosyVoiceConfig / TextFrontendConfig`）
  - `errors.py`、`audio.py`（polyphase 重采样、`StreamingResampler` 跨分片状态化重采样 + PCM16）
  - `text_frontend.py`：禁止二次 TN（`enable_tn=true` 直接拒绝）、标点分句与停顿、发音词典最长匹配
  - `protocol.py`：`TTSAudioChunk`（元数据帧 + 二进制音频）
  - `engine.py`：`TTSSession` / `TTSServiceEngine`（逐段合成、lookahead 标记段末 `is_final`、`seq`、`atomic` 透传、cancel、会话管理）
  - 后端：`backends/mock.py`（确定性静音 PCM16）、`backends/sherpa.py`（**真实 VITS 模型**，模型缓存/共享推理锁/单位文本 LRU 缓存、音色映射、重采样、音量/语速）、`backends/cosyvoice.py`（**CosyVoice 2 原生流式**，zero_shot/instruct2/sft 音色、`add_zero_shot_spk` 音色缓存、`text_frontend=False` 禁二次 TN、`StreamingResampler` 24k→8k/16k、`speed!=1` 退回流式外语速路径）
  - `dialog_adapter.py`：`InProcessTTSStream`、`RemoteTTSStream`（WS 同步客户端）
  - `server.py`：FastAPI，`WS /v1/tts/stream`（配置→ready、segment→JSON 元数据+二进制音频、`cancel`→`cancelled`、`finish`→`done`）、`POST /v1/tts/synthesize`、`GET /healthz`、token 鉴权
- 真实模型 1：`sherpa-onnx` 已安装，示例模型 `vits-piper-zh_CN-xiao_ya-medium-int8`（约 18MB ONNX，缓存 `~/.cache/tts_models/`）。
  - ⚠️ 示例模型 MODEL_CARD 为 **Non-commercial use**，仅本地验证用；生产必须替换许可清晰模型或自研模型。
  - `configs/sherpa_onnx.json` 后端配置（`sample_rate=8000`，可改 16000）。
- 真实模型 2：**CosyVoice 2**（FunAudioLLM，`iic/CosyVoice2-0.5B`，`backends/cosyvoice.py` + `configs/cosyvoice2.json`）。
  - 仓库：`~/.cache/tts_models/CosyVoice`（`git clone --recursive`，含 `third_party/Matcha-TTS`）；模型：`~/.cache/tts_models/CosyVoice2-0.5B`（只下载推理必需文件约 3.8GB）；独立依赖环境：`~/.cache/tts_models/cosyvoice_venv`（以 `py311_deploy` 为 base 的 venv，补装 transformers==4.51.3、hyperpyyaml、conformer、diffusers、x-transformers、openai-whisper、soundfile、scipy、librosa、hydra-core/lightning/wetext 等）。
  - 默认音色为 top-level zero_shot（`prompt_wav=asset/zero_shot_prompt.wav`，`prompt_text=希望你以后能够做的比我还好呦。`），`prepare` 时预注册音色（~0.26s）；`voices` 可按 voice 覆盖为 `instruct2`（自动补 `<|endofprompt|>`）或 `sft`。
  - 关键约束：推理始终 `text_frontend=False`（禁止二次 TN）；CosyVoice2 流式路径忽略 `speed`，故 `speed!=1.0` 时走官方非流式语速路径；`torchaudio>=2.9` 的 torchcodec 依赖问题已由加载器的 `soundfile` 版 `load_wav` 兼容层规避。
  - 实测（RTX 4090，8k 输出，fp16=false）：`cosyvoice_smoke.py` 3 分句 10.0s 音频 / 102 分片，冷启动（含模型加载）TTFB≈9.5–20.5s、总耗时≈12.4–23.4s（受冷加载波动影响）；热身后单分句首包≈0.86–1.16s、RTF≈0.27–0.55；模型首次加载 ≈9–20s。smoke WAV 经 Whisper-base 回听，尾号/金额/日期等关键实体正确；`fp16=true` 实测未明显提速，默认保持 false。
  - ⚠️ 许可：仓库代码 Apache-2.0，权重与示例参考音色的商用许可须核对；不满足时替换授权音色或模型。
- 联调/冒烟：
  - `tts_service/scripts/e2e_demo.py`（Mock 后端，服务端 ↔ DialogMind）
  - `tts_service/scripts/sherpa_smoke.py`（sherpa 真实模型，输出 `/tmp/tts_sherpa_demo.wav`）
  - `tts_service/scripts/cosyvoice_smoke.py`（CosyVoice 2 真实模型，输出 `/tmp/tts_cosyvoice_demo.wav`；须用 cosyvoice 环境 python 运行）
  - sherpa 实测：3 分句 / 83 分片 / 8.2s 音频，生成 3.29s（RTF≈0.40，含首次模型加载），TTFB≈2.14s；经 FunASR 回听关键实体（尾号/金额/日期）正确。
- 测试：`tts_service/tests/` 共 **47 个**（`test_tts_service.py` 20、`test_sherpa_backend.py` 10、`test_cosyvoice_backend.py` 17）。

---

## 4. 当前验证状态

```bash
python3 -m unittest discover -s tests                 # 87 tests OK（dialog_brain）
python3 -m unittest discover -s asr_service/tests     # 34 tests OK
python3 -m unittest discover -s tts_service/tests     # 47 tests OK
python3 eval_demo.py                                  # 11 scenarios / 18 turns / 26 metrics PASS
```

已跑通链路：
1. 文本 → 四层对话大脑 → 回答/trace（`demo.py`）
2. 文本 → 分层评测（`eval_demo.py`）
3. 真实 DeepSeek API 理解/规划/生成（`llm_demo.py`）
4. Mock ASR 流（`asr_demo.py`）
5. 真实 TTS → FunASR 服务端 → WebSocket → DialogMind（`asr_service/scripts/e2e_demo.py --tts`）
6. DialogMind 生成 → TTS 服务端（Mock / sherpa-onnx 真实模型）→ 音频分片/WAV（`tts_service/scripts/e2e_demo.py`、`sherpa_smoke.py`）
7. DialogMind 生成 → TTS 服务端（CosyVoice 2 真实模型，GPU 原生流式）→ 8k PCM 分片/WAV（`tts_service/scripts/cosyvoice_smoke.py`）
8. Mock TTS/Mock ASR → `PlaybackController`（atomic 打断/延迟停止/审计位置）+ `EchoCoordinator`（AEC 参考信号与 mic 清洗、半双工门控、ASR partial 触发 barge-in）→ `playback_demo.py` 与 13 个单测
9. 服务部署：`scripts/deploy_all.sh up` 启动 ASR(8080) + TTS(8090) + 对话大脑 HTTP 服务(8070) → `status`/`logs`/`stop`（见 `docs/deployment.md`）

---

## 5. Git 与未提交内容

- 当前分支：`dev_zhengfu_20261222`（HEAD `b9ba5ff` 接入 CosyVoice 2，已推送）。
- 环境依赖（本机已具备）：Python 3.13（主测试，numpy/scipy/fastapi/uvicorn/websockets/httpx 已重新安装）、`~/.cache/tts_models/cosyvoice_venv`（CosyVoice 2 推理：torch 2.10+cu128/torchaudio/transformers 4.51.3/onnxruntime/modelscope 等）、`py311_deploy`（base）。sherpa-onnx/funasr 模型缓存当前不在本机（如需复现旧链路需重新下载/安装）。
- 未提交/近期改动：PlaybackController + EchoCoordinator（`dialog_brain/playback.py`、`tests/test_playback.py`、`playback_demo.py`）已提交 `1b7bb52`；AEC 准备文档已提交 `d61493d`；本轮新增对话大脑 HTTP 服务（`dialog_brain/server.py`、`__main__.py`、`tests/test_dialog_service.py`）与服务部署脚本（`scripts/deploy_{asr,tts,dialog_brain,all}.sh`、`scripts/lib/common.sh`）及 `docs/deployment.md`。

---

## 6. 后续推进清单（按优先级）

### P0：收尾与规范
1. 提交 PlaybackController + EchoCoordinator 改动（见第 5 节）；
2. 确认模型许可：替换/确认 FunASR 与 TTS 模型的商用许可（当前 TTS 示例模型非商用）。

### P1：TTS 侧（接入顺序第 3–5 步）
1. **PlaybackController（已完成）**：`dialog_brain/playback.py` 按 `TTSChunk.segment_index/atomic/turn_id` 播放；`atomic=true` 插话延迟到该句 `is_final` 后停止，`atomic=false` 在 chunk 边界停止；调用 `TTSStream.cancel()`、`sink.stop()` 并丢弃后续分片；记录 `PlaybackPosition` 审计；`tests/test_playback.py` 9 个控制器测试 + 4 个回声协同测试 + `playback_demo.py`；
2. **与 ASR/AEC 协同（已完成协调层）**：`EchoCoordinator` 将已播音频作为播放参考信号送入 `EchoCanceller`；`aec` 模式清洗 mic 并由 ASR partial/final 触发 barge-in，`half_duplex` 模式在播放中及 `echo_tail_ms` 内静音门控，`passthrough` 透传；`route_mic_frame()` 串联 ASRStream；下一步接入真实 WebRTC/speexdsp AEC 与电话网关 sink，并测打断响应时延；
3. **服务优化**：模型启动预热（当前首包 TTFB 含模型懒加载约 2s）、固定话术音频缓存（澄清/转人工/工具错误；事实句不可缓存）、8k/16k Opus/G.711 编码、并发压测与监控；
4. **模型扩展**：已完成 **CosyVoice 2** 后端（`CosyVoiceTTSBackend`，原生流式，见第 3 节）；`SherpaOnnxTTSBackend` 仍只支持 VITS 配置，按需扩展 Matcha/Kokoro/ZipVoice；CosyVoice 2 还需：预热模型池、金融发音评测集、确认权重/参考音色商用许可、评估 JIT/fp16/TRT 降首包延迟；
5. **发音评测集**：金额/费率/尾号/日期/术语专项 + ASR 回环评测；微调或替换许可合规模型。

### P1：ASR 侧
1. 接入逐轮 `asr.confidence` 的低置信策略（当前仅透传到 `frame.asr`，尚未驱动澄清/复述）；
2. 热词偏置实际生效（`funasr.json` 有热词配置，但 FunASR 流式接口尚未接入偏置逻辑）；
3. 模型性能：FunASR CPU RTF 偏高，需 GPU / 量化 / 更小模型；更新 `onnx_ctc` 或有状态流式模型支持；
4. 补充音频评测集与 WER/实体准确率报告（当前以合成音回放为主）。

### P2：对话大脑本体
1. `pending_confirm` 确认流程、任务完成后自动 `task_closed`（目前任务完成后保持 active/suspended 以复用缓存结果）；
2. 中文金额/数字解析（L1 目前仅阿拉伯数字金额，如“三百元”需 LLM 或补规则）；
3. 多意图拆分、更多意图/工具（当前 mock tools 覆盖 5 个意图）、真实工具接入；
4. 评测集扩容（当前 11 场景/18 轮小型黄金集），分意图统计报表与线上回放；
5. 生成层 `atomic` 链路已在 `PlaybackController` 落地；剩余：配真实播放 sink 与电话网关/AEC 的异步事件循环接入。

---

## 7. 关键踩坑与注意事项

- **运行测试**：service 测试使用 `unittest discover -s <dir>/tests`；直接用 `python3 -m unittest asr_service.tests...` 会被根目录同名命名空间目录遮蔽 import。
- **协议 ack**：ASR WebSocket 每个二进制音频块后发送 `{"type":"ack"}`，`RemoteASRStream` 依赖它判断本块结果结束；TTS WebSocket 是 `JSON 元数据帧 + 二进制音频帧` 成对发送。
- **TTS cancel**：服务端 `cancel` 通过 `session.cancel()` 事件在 chunk 间检查停止并返回 `cancelled`；`atomic` 打断由 `PlaybackController` 决定，服务端只透传标记。
- **Playback 语义**：`atomic=true` 分句开始后不可切半，插话会延迟到该句 `is_final` 播完再停，但已立即请求 TTS cancel/丢弃后续分片；`atomic=false` 在 chunk 边界停止（延迟 ≤ chunk_ms + 当前 sink.write 耗时）。`PlaybackController.request_barge_in()` 线程安全且空闲时返回 False，不会污染下一轮。`EchoCoordinator` 三种模式：`aec`（参考信号+清洗 mic+ASR 触发）、`half_duplex`（播放中+尾音静音门控，ASR 结果不触发）、`passthrough`（网关已做 AEC）。
- **禁止二次 TN**：TTS 文本前端拒绝 `enable_tn=true`；ASR 侧 `repair_asr()` 词表必须等长替换，否则槽位 `span` 失效。
- **模型懒加载**：FunASR、sherpa-onnx 与 CosyVoice 2 模型均在首次使用时加载（CosyVoice 首次加载+音色注册 ~9–20s，热身后单分句首包 ~0.9–1.2s），生产需预热池。
- **CosyVoice 2 踩坑**：
  - 必须传 `text_frontend=False`，否则 CosyVoice 自己的 wetext/ttsfrd 会对已口语化文本二次 TN；本机 wetext 初始化会被 ModelScope 403 打断并打印 “no frontend is avaliable”，但后端强制关闭 TN，不影响合成；
  - `torchaudio>=2.9` 的 `torchaudio.load(..., backend='soundfile')` 走 torchcodec，缺少 libavdevice.so.58 会报错；后端加载器已用 `soundfile` 实现兼容版 `load_wav`；
  - CosyVoice 2 流式 `stream=True` 不支持 `speed`，后端在 `speed!=1.0` 时退回非流式语速路径；流式输出块需状态化重采样（`StreamingResampler`）以免块边界失真；
  - 主测试环境 `python3`（py313）无需安装 torch；真实 CosyVoice 推理必须用 `~/.cache/tts_models/cosyvoice_venv/bin/python`；`cosyvoice_smoke.py` 会检查 torch 并给出安装提示。
- **网络与模型缓存**：本机已缓存 FunASR 模型（~/.cache/modelscope/...）与 sherpa 模型（~/.cache/tts_models/...）；换机器需重新下载或配置 `funasr.model_path` / `TTS_SHERPA_MODEL_DIR`。
- **uvicorn 警告**：使用 `ws="websockets"` 会有 websockets legacy DeprecationWarning，不影响功能。
- **密钥**：`DEEPSEEK_API_KEY` 仅从环境变量读取，未写入仓库；不要在日志/文档中输出密钥。
