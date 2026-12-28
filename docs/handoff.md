# DialogMind-bd 项目交接文档

> 更新时间：2026-12-28
> 分支：`dev_zhengfu_20261222`（HEAD `fdb0355`，工作区干净，已与 origin 同步）
> 说明：远端 `master` 已合并到 `1b7bb52`（PR #8 CosyVoice 2、PR #9 PlaybackController）；本地 `master` 仍停在 `08ad7a6`，落后较远，勿直接按本地 master 判断现状。`d61493d`（AEC 准备文档）与 `fdb0355`（部署脚本 + 对话大脑 HTTP 服务）尚未合入 master。

---

## 1. 项目目标与总体结构

项目由三部分构成，彼此松耦合：

```
DialogMind-bd/
├── dialog_brain/        # 四层对话大脑（纯标准库）+ HTTP 服务 + 播放控制/回声协同
├── asr_service/         # 自研 ASR 服务（独立目录，src layout）
├── tts_service/         # 自研 TTS 服务（独立目录，src layout）
├── docs/                # 总体方案/契约/接入指南/部署指南/AEC 准备/本交接文档
├── scripts/             # 服务部署与启动脚本（deploy_asr/tts/dialog_brain/all.sh）
├── demo.py / eval_demo.py / llm_demo.py / asr_demo.py / tts_demo.py / playback_demo.py
├── tests/               # dialog_brain 测试（87 个）
└── runtime/             # 运行时日志/pid（脚本生成，已 gitignore）
```

### 1.1 `dialog_brain` 四层架构
1. **①理解层** `nlu.py`：L1 规则 / L2 小模型 Protocol / L3 LLM Protocol（DeepSeek 适配）；ASR 修复（等长替换）、槽位 span 回填校验防幻觉、指代从状态摘要解析、ambiguity 显式声明。
2. **②状态层** `state_layer.py`：纯函数 `apply()`、无模型；任务栈 push/suspend/resume/close；槽位挂任务；`subject` 一等字段；4 条不变量；事件溯源 `replay()`；工具结果乐观锁 `apply_tool_result()`（`task_id` + `dispatched_version` 不匹配即丢弃）；鉴权门禁。
3. **③决策层** `decision.py`：风险合规规则一票否决 → 鉴权 → 重试上限 → 已有工具结果直接回答 → 缺失槽位澄清（信息增益排序）→ 候选动作枚举 → 快/慢路径（`FAST_PATH_INTENTS`），慢路径 LLM 只能从枚举候选中选择。
4. **④生成层** `generation.py` + `speech.py`：模板优先、LLM 兜底；事实池只含口语化字段；自研读法（金额元角分/整/零、万分之、日期、尾号）；分句 `atomic` 标记；`fact_bindings`；代码断言（事实/主体/合规词/长度/绑定）；失败 fail-closed 转人工。

### 1.2 编排、契约与播放控制
- `orchestrator.py`：`handle_turn(text, turn_id, asr=ASRResult)`；`handle_asr_result()`（只处理 final）；`consume_asr_stream(stream, chunks)`；逐层 trace 与耗时。
- 输入契约 `asr.py`：`ASRResult`、`ASRStream`、`MockASR`。
- 输出契约 `tts.py`：`TTSChunk`、`TTSStream`、`MockTTS`、`synthesize_generation()`、`chunks_to_pcm()`。
- 播放控制 `playback.py`：`PlaybackController` 按 `turn_id/segment_index/atomic` 播放：
  - `atomic=true` 分句开始后 barge-in 延迟到该句 `is_final` 播完再停；`atomic=false` 在 chunk 边界停止；
  - 停止时调用 `TTSStream.cancel()`、`AudioSink.stop()` 并丢弃后续分片；`PlaybackResult` 记录 `PlaybackPosition`/事件审计；
  - `EchoCoordinator` 三模式：`aec`（播放参考信号送 `EchoCanceller.feed_reference()` + `process_mic()` 清洗 mic + ASR partial/final 触发 barge-in）、`half_duplex`（播放中 + `echo_tail_ms` 静音门控，ASR 不触发）、`passthrough`（网关已做 AEC）；提供 `route_mic_frame()` 串联 ASRStream、`reference_callback`、`min_barge_in_confidence`。
- 策略表 `contracts.py`：必填槽位、意图→工具、鉴权等级、信息增益、推断默认值、接受阈值、快路径等。

### 1.3 DeepSeek LLM 集成
- `llm.py`：标准库 `urllib` 调 DeepSeek `/chat/completions`（默认 `deepseek-flash`，JSON mode，`thinking=disabled`）。
  - `DeepSeekUnderstander`：槽位 span 确定性锚定回原话，找不到则交层①丢弃；
  - `DeepSeekPlanner`：慢路径只可选枚举候选；
  - `DeepSeekGenerator`：只看口语化 fact_pool，输出仍走层④断言；
  - 环境变量：`DEEPSEEK_API_KEY`（本机已配置，不入库）、可选 `DEEPSEEK_BASE_URL / DEEPSEEK_MODEL`。
- `llm_demo.py`：真实 API 冒烟。

### 1.4 对话大脑 HTTP 服务与部署脚本
- 服务入口：`dialog_brain/server.py` + `dialog_brain/__main__.py`（纯标准库 `ThreadingHTTPServer`，`python3 -m dialog_brain`，默认 `0.0.0.0:8070`）。
  - `GET /healthz`；
  - `POST /v1/dialog/turn`：`{"session_id","turn_id","text"}` → `action` / `output`（含分句与 atomic）/ `state_version` / `latency_ms` / `trace`；
  - 按 `session_id` 维护 `Orchestrator`，同会话用锁串行；会话存内存、LRU 上限 `DIALOG_MAX_SESSIONS`（重启丢失）；
  - 环境变量：`DIALOG_HOST/DIALOG_PORT/DIALOG_AUTH_LEVEL/DIALOG_ASR_CONFIDENCE/DIALOG_MAX_SESSIONS/DIALOG_AUTH_TOKEN`。
- 部署脚本（详见 `docs/deployment.md`）：
  - `scripts/deploy_dialog_brain.sh`（8070）、`scripts/deploy_asr.sh`（8080）、`scripts/deploy_tts.sh`（8090）、`scripts/deploy_all.sh`（总脚本）；公共函数在 `scripts/lib/common.sh`；
  - 动作：`up`（默认，部署+启动）、`deploy`、`start`、`stop`/`down`、`restart`、`status`、`logs`、`run`（前台）、`help`；
  - 总脚本按 `asr → tts → dialog_brain` 启动、逆序停止；启动失败回滚本次新启动服务；支持指定服务名（`asr|tts|dialog_brain|dialog`）；
  - pid/日志在 `runtime/pids`、`runtime/logs`；健康检查 `/healthz`；支持 `SKIP_INSTALL=1`、`PIP_INDEX_URL`、`START_TIMEOUT`、`RUNTIME_DIR`、`HEALTH_HOST`；
  - 预检：ASR/TTS 检查配置 JSON 与基础依赖；按后端检查 `funasr`/`onnxruntime`/`sherpa_onnx`/CosyVoice 依赖与模型路径；TTS 的 cosyvoice 后端自动优先 `~/.cache/tts_models/cosyvoice_venv/bin/python`（可由 `TTS_PYTHON` 覆盖）。
- 已实测：`scripts/deploy_all.sh up` 拉起三服务，三个 `/healthz` 正常，`POST /v1/dialog/turn` 返回正确分句；`stop/status` 正常；CosyVoice 配置预检自动切换 venv 通过。

---

## 2. `asr_service`（自研 ASR 服务）

- 文档：`asr_service/docs/technical_design.md`、`open_source_models.md`、`asr_service/README.md`
- 模块（`asr_service/src/asr_service/`）：
  - `config.py`、`audio.py`、`features.py`（Fbank）、`vad.py`（能量 VAD + endpointing）、`decoder.py`（CTC greedy）、`calibration.py`（温度校准 + ECE）、`postprocess.py`（归一化 + 可选 ITN）、`protocol.py`
  - `engine.py`：`ASRSession` / `ASREngine`（VAD 切句 → 特征或原始音频 → 后端 → 后处理 → partial/final）
  - 后端：`backends/scripted.py`（脚本回放）、`backends/onnx_ctc.py`（stateless CTC ONNX 包装）、`backends/funasr.py`（真实流式模型适配，`requires_raw_audio=True`，16k 重采样，chunk_size `[0,10,5]`，增量文本累加，final flush）
  - `dialog_adapter.py`：`DialogMindASRStream`（进程内）、`RemoteASRStream`（WebSocket 同步客户端）
  - `server.py`：FastAPI，`WS /v1/asr/stream`（配置→ready、二进制音频→partial/final+`ack`、`eos`），`POST /v1/asr/transcribe`，`GET /healthz`，Bearer token
- 历史已验证真实模型：FunASR `paraformer-zh-streaming`（`funasr 1.5.0`，ModelScope 缓存约 840MB）；`e2e_demo.py --tts` 跑通过两轮账单对话；CPU RTF 约 0.8–1.1，`default_confidence=0.85` 占位。
  - ⚠️ 当前本机环境（2026-12-28）`python3`(py313) 未安装 `funasr`，FunASR 模型缓存也不在本机；复现真实链路需 `pip install funasr` 并重新下载模型。`configs/default.json`（scripted）可直接运行。
- 测试：`asr_service/tests/` 共 **34 个**（`test_asr_service.py` 24、`test_funasr_backend.py` 8、`test_remote_integration.py` 2），当前环境 mock 测试全部通过。

---

## 3. `tts_service`（自研 TTS 服务）

- 文档：`tts_service/docs/technical_design.md`、`open_source_models.md`、`tts_service/README.md`
- 模块（`tts_service/src/tts_service/`）：
  - `config.py`（`ServiceConfig / MockBackendConfig / SherpaOnnxConfig / CosyVoiceConfig / TextFrontendConfig`）
  - `errors.py`、`audio.py`（polyphase 重采样、`StreamingResampler` 跨分片状态化重采样 + PCM16）
  - `text_frontend.py`：禁止二次 TN（`enable_tn=true` 直接拒绝）、标点分句与停顿、发音词典最长匹配
  - `protocol.py`：`TTSAudioChunk`（元数据帧 + 二进制音频）
  - `engine.py`：`TTSSession` / `TTSServiceEngine`（逐段合成、lookahead 标记段末 `is_final`、`seq`、`atomic` 透传、cancel、会话管理）
  - 后端：`backends/mock.py`（确定性静音 PCM16）、`backends/sherpa.py`（真实 VITS 模型，模型缓存/共享推理锁/单位文本 LRU 缓存、音色映射、重采样、音量/语速）、`backends/cosyvoice.py`（CosyVoice 2 原生流式，zero_shot/instruct2/sft 音色、`add_zero_shot_spk` 音色缓存、`text_frontend=False` 禁二次 TN、`StreamingResampler` 24k→8k/16k、`speed!=1` 退回非流式语速路径）
  - `dialog_adapter.py`：`InProcessTTSStream`、`RemoteTTSStream`（WS 同步客户端）
  - `server.py`：FastAPI，`WS /v1/tts/stream`（配置→ready、segment→JSON 元数据+二进制音频、`cancel`→`cancelled`、`finish`→`done`）、`POST /v1/tts/synthesize`、`GET /healthz`、token 鉴权
- 真实模型 1：**sherpa-onnx VITS**：后端与历史验证已完成（示例 `vits-piper-zh_CN-xiao_ya-medium-int8`，见 `tts_service/README.md`，输出 WAV `/tmp/tts_sherpa_demo.wav`）。
  - ⚠️ 示例模型 MODEL_CARD 为 **Non-commercial use**，仅本地验证；生产必须替换许可清晰模型或自研模型；
  - ⚠️ 当前本机 py313 未安装 `sherpa_onnx`，示例模型缓存也不在本机；使用 `TTS_CONFIG=tts_service/configs/sherpa_onnx.json` 前需重新安装/下载（部署脚本会预检失败并提示）。
- 真实模型 2：**CosyVoice 2**（FunAudioLLM，`iic/CosyVoice2-0.5B`，`backends/cosyvoice.py` + `configs/cosyvoice2.json`）。
  - 本机已具备：仓库 `~/.cache/tts_models/CosyVoice`（含 `third_party/Matcha-TTS`）、模型 `~/.cache/tts_models/CosyVoice2-0.5B`（推理必需文件约 3.8GB）、依赖环境 `~/.cache/tts_models/cosyvoice_venv`（以 `py311_deploy` 为 base 的 venv，torch 2.10+cu128 等）；
  - 默认音色 zero_shot（`prompt_wav=asset/zero_shot_prompt.wav`，`prompt_text=希望你以后能够做的比我还好呦。`），`prepare` 预注册音色（~0.26s）；`voices` 可覆盖为 `instruct2`（自动补 `<|endofprompt|>`）或 `sft`；
  - 关键约束：推理始终 `text_frontend=False`；CosyVoice2 流式路径忽略 `speed`，`speed!=1.0` 退回官方非流式路径；`torchaudio>=2.9` 的 torchcodec 问题由加载器的 `soundfile` 版 `load_wav` 兼容层规避；
  - 实测（RTX 4090，8k，fp16=false）：`cosyvoice_smoke.py` 3 分句 10.0s 音频/102 分片，冷启动（含模型加载）TTFB≈9.5–20.5s、总耗时≈12.4–23.4s（冷启动波动大）；热身后单分句首包≈0.86–1.16s、RTF≈0.27–0.55；模型首次加载≈9–20s；Whisper-base 回听尾号/金额/日期正确；`fp16=true` 未见明显提速，默认 false；
  - 商用许可：仓库代码 Apache-2.0，权重与示例参考音色商用许可须核对。
- 测试：`tts_service/tests/` 共 **47 个**（`test_tts_service.py` 20、`test_sherpa_backend.py` 10、`test_cosyvoice_backend.py` 17；fake 模型/契约测试，不依赖 torch/sherpa/funasr）。

---

## 4. 当前验证状态

```bash
python3 -m unittest discover -s tests                 # 87 tests OK（dialog_brain）
python3 -m unittest discover -s asr_service/tests     # 34 tests OK（当前 mock/scripted 环境）
python3 -m unittest discover -s tts_service/tests     # 47 tests OK（fake 模型环境）
python3 eval_demo.py                                  # 11 scenarios / 18 turns / 26 metrics PASS
```

已跑通/已验证：
1. 文本 → 四层对话大脑 → 回答/trace（`demo.py`）
2. 文本 → 分层评测（`eval_demo.py`）
3. 真实 DeepSeek API 理解/规划/生成（`llm_demo.py`，需环境变量 key）
4. Mock ASR 流（`asr_demo.py`）
5. 真实 TTS → FunASR 服务端 → WebSocket → DialogMind（`asr_service/scripts/e2e_demo.py --tts`，需 funasr 与模型）
6. DialogMind 生成 → TTS 服务端（Mock / sherpa-onnx 真实模型）→ 音频分片/WAV（`tts_service/scripts/e2e_demo.py`、`sherpa_smoke.py`）
7. DialogMind 生成 → TTS 服务端（CosyVoice 2 真实模型，GPU 原生流式）→ 8k PCM 分片/WAV（`tts_service/scripts/cosyvoice_smoke.py`）
8. Mock TTS/Mock ASR → `PlaybackController`（atomic 打断/延迟停止/审计位置）+ `EchoCoordinator`（AEC 参考信号与 mic 清洗、半双工门控、ASR partial 触发 barge-in）→ `playback_demo.py` 与 `tests/test_playback.py` 13 个测试
9. 服务部署：`scripts/deploy_all.sh up` 启动 ASR(8080) + TTS(8090) + 对话大脑 HTTP 服务(8070) → `status`/`logs`/`stop`（见 `docs/deployment.md`）；`tests/test_dialog_service.py` 4 个 HTTP 测试
10. 真实 AEC / 电话网关 sink / 打断时延评测的前置准备与分析见 `docs/aec_telephony_preparation.md`（尚未实现真实适配器与评测台）

---

## 5. Git 与当前环境

- 当前分支：`dev_zhengfu_20261222`，HEAD `fdb0355`，工作区干净，与 `origin/dev_zhengfu_20261222` 同步。
- 远端 `origin/master` 已合并 PR #8（CosyVoice 2，`b9ba5ff`）与 PR #9（PlaybackController，`1b7bb52`，merge `d4e0157`）；dev 比 origin/master 多两个提交：`d61493d`（AEC 准备文档）、`fdb0355`（部署脚本 + 对话大脑 HTTP 服务），如需进入 master 需再提 PR。
- 本地 `master` 仍停在 `08ad7a6`（落后 origin/master 多次 merge），操作前注意切到 `dev_zhengfu_20261222` 或先与远端同步。
- 近期提交：
  - `b9ba5ff` 接入 CosyVoice 2 真实 TTS 后端
  - `1b7bb52` 落地播放控制器（atomic 打断 + ASR/AEC 协同）
  - `d61493d` 补充真实 AEC/电话网关 sink/时延评测准备文档
  - `fdb0355` 完成三模块部署/启动脚本 + 总脚本 + 对话大脑 HTTP 服务 + 部署文档
- 本机环境（2026-12-28 核查）：
  - `python3` = py313，已装 `numpy/scipy/fastapi/uvicorn/websockets/httpx`；未装 `funasr/sherpa_onnx/torch/onnxruntime/soundfile`（主测试用 fake/mock 不需它们）；
  - CosyVoice 2 推理环境 `~/.cache/tts_models/cosyvoice_venv/bin/python`（python3.11，torch 2.10+cu128/torchaudio/transformers 4.51.3 等）存在；CosyVoice 仓库、CosyVoice2-0.5B 模型存在；
  - FunASR 模型缓存与 sherpa 示例模型缓存当前不在本机；`DEEPSEEK_API_KEY` 仅从环境变量读取，未入库；
  - 双 RTX 4090 可用；`pip` 全局配置曾指向清华源（当前返回 403），安装新依赖时如失败可设 `PIP_INDEX_URL=https://pypi.org/simple` 或可用镜像。

---

## 6. 后续推进清单（按优先级）

### P0：收尾与规范
1. 将 `dev_zhengfu_20261222` 的 `d61493d`、`fdb0355`（以及可能的后续提交）通过 PR 合入 `master`；
2. 确认模型/音色商用许可：FunASR、sherpa 示例模型（非商用）、CosyVoice2-0.5B 权重与参考音色；
3. 生产部署补充：日志轮转、systemd/supervisor unit 示例、监控探活与密钥管理（当前 `docs/deployment.md` 已有部署脚本与环境变量说明）。

### P1：真实 AEC / 电话网关 / 打断时延评测（按 `docs/aec_telephony_preparation.md` 推进）
1. 先定 AEC 归属（网关侧 AEC / 本机 WebRTC AEC3 / speexdsp / 半双工兜底）与电话网关音频/停止语义（8k G.711/16k Opus、帧长、jitter buffer、`stop()` 清队列能力）；
2. 实现 `TelephonyAudioSink`（`AudioSink`）与真实 `EchoCanceller` 适配器：参考信号 re-frame 到 10/20ms、音视频时钟对齐、AEC reset 与 `echo_tail_ms` 校准；
3. 给 `PlaybackController`/`EchoCoordinator`/sink 增补单调时间戳埋点（语音起始、ASR partial/final、`request_barge_in`、`cancel`、`sink.stop`、线路最后一帧），搭脚本化打断评测台；
4. 建回声仿真/声学回环数据与插话场景矩阵（atomic / non-atomic / 分句间隙 × 三模式 × 编码/抖动），输出打断检测/停止时延 p50/p95/p99、atomic 违规率（目标 0）、误打断/漏打断、双讲 WER、ERLE 等报告；
5. 仍需：TTS 模型预热池（CosyVoice 冷加载 9–20s）、固定话术音频缓存（事实句不可缓存）、8k/16k 编码、并发与稳定性压测。

### P1：ASR 侧
1. 接入逐轮 `asr.confidence` 的低置信策略（当前仅透传到 `frame.asr`，尚未驱动澄清/复述）；
2. 热词偏置实际生效（`funasr.json` 有热词配置，但 FunASR 流式接口尚未接入偏置逻辑）；
3. 模型性能：FunASR CPU RTF 偏高，需 GPU / 量化 / 更小模型；更新 `onnx_ctc` 或有状态流式模型支持；
4. 补充音频评测集与 WER/实体准确率报告；当前环境复现 FunASR 链路需重新安装 funasr 与下载模型。

### P1：TTS 侧模型与发音
1. **CosyVoice 2 已接入**：补预热模型池、金融发音评测集、权重/参考音色许可确认、评估 JIT/fp16/TRT 首包优化；
2. **Sherpa**：`SherpaOnnxTTSBackend` 目前只支持 VITS 配置，可按需扩展 Matcha/Kokoro/ZipVoice；当前环境需重新安装 `sherpa-onnx` 与下载许可清晰模型；
3. 发音评测集：金额/费率/尾号/日期/术语专项 + ASR 回环评测；微调或替换合规模型。

### P2：对话大脑本体
1. `pending_confirm` 确认流程、任务完成后自动 `task_closed`（目前任务完成后保持 active/suspended 以复用缓存结果）；
2. 中文金额/数字解析（L1 目前仅阿拉伯数字金额，如“三百元”需 LLM 或补规则）；
3. 多意图拆分、更多意图/工具（当前 mock tools 覆盖 5 个意图）、真实工具接入；
4. 评测集扩容（当前 11 场景/18 轮小型黄金集），分意图统计报表与线上回放；
5. 对话大脑 HTTP 服务持久化（当前会话状态仅内存、LRU，重启丢失）与鉴权/限流加固；
6. 播放控制接入真实电话网关 sink 与异步事件循环（当前 `PlaybackController.play_generation()` 为同步接口）。

---

## 7. 关键踩坑与注意事项

- **运行测试**：service 测试使用 `unittest discover -s <dir>/tests`；直接用 `python3 -m unittest asr_service.tests...` 会被根目录同名命名空间目录遮蔽 import。
- **协议 ack**：ASR WebSocket 每个二进制音频块后发送 `{"type":"ack"}`，`RemoteASRStream` 依赖它判断本块结果结束；TTS WebSocket 是 `JSON 元数据帧 + 二进制音频帧` 成对发送。
- **TTS cancel**：服务端 `cancel` 通过 `session.cancel()` 事件在 chunk 间检查停止并返回 `cancelled`；`atomic` 打断由 `PlaybackController` 决定，服务端只透传标记。
- **Playback 语义**：`atomic=true` 分句开始后不可切半，插话会延迟到该句 `is_final` 播完再停（已立即 cancel stream 并丢弃后续分片）；`atomic=false` 在 chunk 边界停止（延迟 ≤ chunk_ms + 当前 `sink.write` 耗时）。`request_barge_in()` 线程安全且空闲时返回 False，不会污染下一轮。`EchoCoordinator` 半双工模式 ASR 不触发 barge-in，需要网关/硬件信号直接调用 `request_barge_in()`。
- **部署脚本**：默认配置是 scripted/mock 后端，真实模型需 `ASR_CONFIG`/`TTS_CONFIG` 切换；脚本预检会检查后端依赖与模型路径；CosyVoice TTS 自动使用 `~/.cache/tts_models/cosyvoice_venv/bin/python`（`TTS_PYTHON`/`COSYVOICE_VENV_PYTHON` 可覆盖）；运行态 pid/日志在 `runtime/`；`SKIP_INSTALL=1` 可跳过 pip，安装失败可设 `PIP_INDEX_URL`。
- **禁止二次 TN**：TTS 文本前端拒绝 `enable_tn=true`；CosyVoice 后端始终传 `text_frontend=False`；ASR 侧 `repair_asr()` 词表必须等长替换，否则槽位 `span` 失效。
- **模型懒加载**：FunASR、sherpa、CosyVoice 2 均首次使用时加载（CosyVoice 首次加载+音色注册约 9–20s，热身后单分句首包约 0.9–1.2s），生产需预热池。
- **CosyVoice 2 踩坑**：
  - 必须传 `text_frontend=False`，否则 CosyVoice 自己的 wetext/ttsfrd 会对已口语化文本二次 TN；本机 wetext 初始化会被 ModelScope 403 打断并打印 “no frontend is avaliable”，但后端强制关闭 TN，不影响合成；
  - `torchaudio>=2.9` 的 `torchaudio.load(..., backend='soundfile')` 走 torchcodec，缺少 libavdevice.so.58 会报错；后端加载器已用 `soundfile` 实现兼容版 `load_wav`；
  - CosyVoice 2 流式 `stream=True` 不支持 `speed`，后端在 `speed!=1.0` 时退回非流式语速路径；流式输出块需状态化重采样（`StreamingResampler`）以免块边界失真；
  - 主测试环境 `python3`（py313）无需 torch；真实 CosyVoice 推理必须用 `~/.cache/tts_models/cosyvoice_venv/bin/python`；`cosyvoice_smoke.py` 会检查 torch 并给出安装提示。
- **对话大脑服务**：纯标准库 `ThreadingHTTPServer`，会话状态仅内存；可选 `DIALOG_AUTH_TOKEN` 仅保护 `POST /v1/dialog/turn`，`/healthz` 无需鉴权；生产需前置网关或加固。
- **网络与模型缓存**：本机当前已缓存 CosyVoice 仓库/模型，但 FunASR 与 sherpa 模型缓存不在本机；换机器需重新下载或配置 `funasr.model_path` / `TTS_SHERPA_MODEL_DIR` / `TTS_COSYVOICE_*`。
- **uvicorn 警告**：使用 `ws="websockets"` 会有 websockets legacy DeprecationWarning，不影响功能。
- **密钥**：`DEEPSEEK_API_KEY` 仅从环境变量读取，未写入仓库；不要在日志/文档中输出密钥。
