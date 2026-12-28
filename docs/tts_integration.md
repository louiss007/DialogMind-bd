# TTS 接入准备与改造指南

> 适用于当前代码分支 `dev_zhengfu_20261222`（`dialog_brain` 四层架构 + `asr_service`）

接入 TTS 前要准备的内容，同样分为**外部资源准备**和**仓库内改造**两部分。好消息是：生成层已经按 TTS 的需要输出 `GenerationResult`（分句 `segments`、`atomic` 标记、`fact_bindings`），并且所有金额、日期和尾号都已由 `speech.py` 转成口语化中文，因此 TTS 侧的主要工作集中在**流式合成、播放控制（打断）和与 ASR 的协同**上。

## 一、外部资源准备

### 1. 确定接入形态

- **流式 TTS**：输入文本分片后，边合成就边返回音频流（WebSocket、gRPC 或 HTTP chunked），以满足首响延迟要求；客服电话场景基本必须使用流式。
- 如果使用**非流式 HTTP**，单句合成后再播放也可以，但首包延迟会明显增加，需要配合模板音频缓存或预合成。
- 输出音频格式：电话网关常用 **8k/16k PCM16、Opus、G.711 A-law/μ-law**；需要确认采样率、编码、声道和分片大小（20–100ms）。

### 2. 选择引擎与账号

- 云厂商（火山、讯飞、阿里、腾讯等）：需要 `appId / apiKey / secret / cluster / voice_id`，并确认并发配额、计费、超时与重连策略。
- 自研或开源自托管（CosyVoice、Fish Speech、GPT-SoVITS、Bert-VITS2 等）：需要 GPU 资源，并确认模型许可、推理延迟、并发流数、显存占用、部署和版本管理。
- 合规方面：金融通话录音和合成语音的留存、告知义务、数据不出域要求；如果是自定义音色或声音克隆，还需要语音授权材料。

### 3. 音色与发音资产

- 选择音色（voice_id）、语速、音调、音量、客服语气；是否需要多音色，例如男性或女性、升级到人工专员时的转接提示音。
- **发音词典与多音字**：金融术语和单位（尾号、账单、挂失、额度、费率、元/角/分）中多音字的读法要确认。
- **注意重复文本归一化**：`speech.py` 已输出口语化中文，例如“一千一百五十元整”“十二月二十五号”“尾号五六七八”，应尽量**关闭或弱化 TTS 厂商的 TN/数字归一化**，避免二次规整导致“一百一十五万”这类错误读法；同时确认厂商对中文逗号、句号等标点的韵律处理。
- 是否需要 SSML（停顿、重音、语速微调），以及当前 `segments` 的逗号、句号是否足以提供韵律边界。

### 4. 延迟与稳定性要求

- 首包延迟（TTFB）目标：例如 p95 ≤ 200–300ms，与 ASR 理解、决策和生成一起控制在首响 ≤ 800ms 预算内。
- 预连接连接池、超时与重连、降级策略（备用引擎或缓存话术音频）。
- 合成失败或断流时的处理：尤其**不要截断 atomic 句**，例如“一千一百五十元整”不能只播一半。

### 5. 评测音频与标准

- 准备发音测试集：典型金额（1150.00 元、0.05% 费率）、卡号尾号、日期、订单号、业务术语，验证 TTS 实际播报是否与 `speech.py` 规则一致。
- 指标：TTFB p50/p95、合成 RTF、停连自然度（人工盲测 MOS/可听性）、术语发音准确率、打断响应时延、合成失败率、超时率。

## 二、当前代码需要改造的点

现有仓库**还没有 TTS 模块**，需要新增一层，把 `GenerationResult` 接出去：

### 1. 新增 `tts` 适配层（建议 `dialog_brain/tts.py` 或独立 `tts_service/`）

- 定义 `TTSResult/TTSChunk`（`audio`、`is_final`、`segment_index`、`turn_id`、时间戳）和 `TTSStream` Protocol：
  - `start(turn_id, voice/config)`、`synthesize_segment(text)`、`finish()`
- 提供一个 **MockTTS**（例如直接返回无声 PCM，或按字数生成的占位音频），用于本地单测和联调。
- 接入真实引擎适配器（云厂商或自研），输入应**逐段**接收 `OutputSegment.text`，并把 `atomic`、segment 序号、`turn_id` 透传到播放控制。

### 2. 接入播放控制与打断（barge-in）

- 生成层已输出 `segments` 和 `atomic`：
  - `atomic=True`（金额、日期、尾号、额度句）**不可打断**，必须整句播完；
  - `atomic=False` 可在句间打断。
- **已落地** `dialog_brain/playback.py`：
  - `PlaybackController.play_generation(result, stream, turn_id, sample_rate=..., voice=...)` 按 `TTSChunk.turn_id/segment_index/atomic` 逐块写入 `AudioSink`，返回 `PlaybackResult`（状态、`PlaybackPosition`、中断审计 `events` 等）；
  - `atomic=True` 分句开始后收到 `request_barge_in()` 会延迟到该句 `is_final` 播完再停止，随后立即调用 `TTSStream.cancel()`、`AudioSink.stop()` 并丢弃后续分片/分句；
  - `atomic=False` 在 chunk 边界停止（延迟 ≤ chunk_ms + 当前 sink.write），记录 `interrupted_at`（segment/chunk/文本/已播毫秒）；
  - `EchoCoordinator` 与 ASR / AEC 协同：已播音频作为参考信号送入 `EchoCanceller.feed_reference()`；`aec` 模式用 `process_mic()` 清洗后再喂 ASR，ASR partial/final 经 `feed_asr_result()` 触发 barge-in；`half_duplex` 模式在播放中与 `echo_tail_ms` 内输出静音门控；`passthrough` 交给电话网关 AEC；`route_mic_frame(asr_stream, pcm)` 可直接串联 ASRStream；
  - `tests/test_playback.py`（13 个测试）与 `playback_demo.py` 覆盖立即打断、atomic 延迟打断、边界打断、失败清理、AEC 参考/清洗、半双工门控、ASR 触发等。
- 如果 TTS 是同步阻塞调用，`Orchestrator` 现在整体同步；真正通话流需要外层异步事件循环或线程承载播放与合成（`PlaybackController` 已做线程安全 barge-in 请求与回调 hook，可接入异步/线程播放器）。

### 3. 编排层改造

- `Orchestrator.handle_turn` 返回 `TurnResult` 后，把 `result.output` 交给 TTS 播放器；或者在编排器内部增加可选 `tts` 回调，使 `answer / clarify / escalate / retry_notice` 四类输出都走同一套 TTS 链路。
- 记录 `turn_id` 和 `segment_index` 到 trace，便于把音频、`fact_bindings` 和 ASR 原文串成审计链。
- 生成断言失败的 fail-closed 话术（转人工）同样要能播报。

### 4. 与 ASR / 状态层协同

- 用户打断时若上一轮还有异步工具返回，现有 `state_layer.apply_tool_result()` 的乐观锁（`version` 校验）会丢弃迟到结果；
- TTS 播放期间 ASR 不应把播报声识别成用户语音（AEC 或 VAD 门控）；
- 如果播放被打断在非 atomic 句，向用户输出时可以记录中断位置作为审计信息。

### 5. 缓存与优化（可选）

- 固定话术（澄清、转人工、工具错误）可以预合成缓存音频，绕过实时合成，降低首响与成本；
- 模板化回答的首句也可缓存，但**涉及金额、日期、尾号等事实的句子绝不能缓存**（否则会出现串话或陈旧事实）。

## 三、建议的接入顺序

1. **已完成**：先写 `TTSStream` Protocol 和 `MockTTS`，把 `GenerationResult → 分段音频` 的链路和单测跑通；
   - `dialog_brain/tts.py`：`TTSChunk`、`TTSStream` Protocol、`MockTTS`（确定性静音 PCM16）、`synthesize_generation()`、`chunks_to_pcm()`、错误类型 `TTSError/TTSStreamError/TTSCancelledError`
   - `tests/test_tts.py`（10 个测试）、`tts_demo.py`（Orchestrator 输出 → MockTTS 分片音频演示）
   - 链路保证：按 segment 顺序、逐段透传 `atomic`/`turn_id`/`segment_index`，每段末块 `is_final=True`，异常时仍 `close()`，不修改 `GenerationResult`
2. **已完成**：接入流式 TTS 真实适配器（sherpa-onnx VITS / CosyVoice 2，见 `tts_service/`）；
3. **已完成**：播放控制器 `dialog_brain/playback.py`（`PlaybackController`）+ 回声协同 `EchoCoordinator`（AEC / 半双工 / 参考信号 / ASR 触发 barge-in），测试 `tests/test_playback.py` 与 `playback_demo.py`；真实电话网关 sink / WebRTC AEC 适配待接入；
4. 补发音测试集（金额、费率、尾号、日期）和延迟压测；
5. 再加固定话术缓存、备用引擎与监控告警。

---

确定具体 TTS 厂商（或自研模型）后，可按其接口协议实现 `tts.py` 适配器和 MockTTS，并在现有四层输出上接入 `atomic` 播放控制。

---

## 四、第 2 步能否接入自研 TTS 模型

**可以。** 和 ASR 一样，`TTSStream` 适配层只依赖**接口契约**，不依赖上游是云厂商还是自研模型。第 2 步可以写成：**“接入自研 TTS 的流式合成服务（或非流式批量合成），产出 `TTSChunk`/音频流”**——和原表述等价，只是把“一家厂商”换成“自研服务”，协议对齐后上层无感知。

### 1. 接口契约与输出格式

适配器需拿到并填充：

- `audio`：PCM16 / Opus 等音频分片
- `is_final`：当前句/段是否合成结束
- `segment_index`、`turn_id`：与 `OutputSegment` 对齐
- `timestamps`（可选）：每段音频的起止时间或时长
- 流式接口：WebSocket、gRPC 或 HTTP chunked；支持**文本分片输入 → 音频分片输出**，以及首包较快返回

### 2. 推理形态与延迟

- 理想是**流式合成（streaming TTS）**：首包延迟 TTFB p95 ≤ 200–300ms，才能与 ASR、理解、决策、生成一起压在首响 ≤ 800ms 预算内。
- 若自研模型只能**整句合成（非流式）**也能接，但首句延迟会变高；可通过短句切分、固定话术预合成缓存、并发预取来缓解。
- 不要求模型自己支持流式文本切分；可以按 `segments` 逐段送，适配器内部做句子分块和流式输出。

### 3. 音频参数

- 输出采样率按电话网关要求：8k 或 16k、单声道、PCM16 / Opus / G.711。
- 帧/分片长度（20–100ms）可配置；与 ASR 侧和网关格式对齐，避免重复转码。
- 合成速度（RTF）与并发：GPU 上单流 RTF 最好 < 0.5，需要压测单卡并发流数、显存占用和长文本表现。

### 4. 口语化文本的兼容性（很关键）

- 生成层 `speech.py` 已经输出**口语化中文**（“一千一百五十元整”“十二月二十五号”“尾号五六七八”“万分之五”），自研模型的前端**不要再次做数字归一化/TN**，否则可能二次规整读错；文本前端应按“已规范化口语文本”处理。
- 保留对中文标点（逗号/句号）的停顿和韵律处理；模型需支持金融术语、多音字（行/还/重等）的自定义发音词典。
- 需要输出清晰可辨的金额、尾号、日期读法，建议准备发音测试集做回归。

### 5. 播放控制与打断支持

- 自研服务需支持**取消正在进行的合成**：用户打断时能终止当前 turn 后续音频；
- 适配器/播放控制器遵守 `atomic` 标记：金额、日期、尾号、额度句不可打断，非 atomic 句间可打断；
- 合成失败或断流时不能截断 atomic 句，需要重试、备用引擎或完整重合成机制。

### 6. 音色与合规

- 音色、语速、音调、客服语气可固定配置；若做声音克隆/定制音色，需要授权材料与合规评估；
- 私有化部署满足录音和合成音频不出域；合成语音的告知义务、留存与审计按金融合规要求执行；
- 模型版本、配置可追溯，支持灰度发布和回滚。

### 7. 工程与运维

- 部署资源（GPU/CPU）、并发流数、首包与整句延迟 p50/p95、RTF；
- 超时、断连重连、限流、健康检查、模型池预热；
- 监控：TTFB、合成失败率、超时率、空音频率、GPU 利用率；
- 高可用：可保留一个云厂商 TTS 作为 fallback（同一 `TTSStream` 契约，切换成本低）；
- 固定话术（澄清、转人工、工具错误）可预合成缓存；但**含金额/日期/尾号等事实的句子不可缓存**。

### 8. 对当前代码的影响

不需要改四层架构，只需：

1. 新增 `TTSStream` / `TTSChunk` 契约和 `MockTTS`（本地联调/单测）；
2. 新增 `SelfHostedTTSAdapter`（实现同一套流式接口，逐段接收 `OutputSegment.text`，透传 `atomic`、`turn_id`、segment 序号）；
3. 加一个播放控制器：按 segment 播放、遵守 `atomic` 打断规则、支持取消；
4. 与 ASR 侧做半双工或 AEC 回声协同，避免自播声音被识别成用户输入；
5. 用发音测试集和延迟压测验证（复用现有 `GenerationResult` 做回归）。
