# 接入真实 AEC、电话网关 Sink 与打断时延评测前置准备

> 适用于当前 `dialog_brain/playback.py`（`PlaybackController` + `EchoCoordinator`）与 `tts_service` / `asr_service` 体系。
> 目标：接入真实 AEC、电话网关播放 sink，并建立可量化、可回归的 barge-in 打断时延评测。

接入真实 AEC、电话网关 sink 和时延评测前，建议先完成下面几类准备，避免做到一半发现音频格式、时钟或打断语义对不上。

## 1. 先确定架构边界与接口契约

### AEC 放在哪一层

三选一，先定清楚，否则参考信号和 mic 音频难以对齐：

1. **网关侧 AEC**（推荐优先，电话网关/PBX/SBC/云呼叫平台自带）
   - 我们只做 `passthrough`，必要时用 `reference_callback` 留存播放参考信号做审计/排障；
   - 需要确认网关 AEC 是否覆盖外呼、回声尾音、双讲，以及是否会给 ASR 清洗后的 PCM。
2. **本机软件 AEC**（WebRTC AEC3 / speexdsp 等）
   - 需要实现 `dialog_brain.playback.EchoCanceller` 协议：`feed_reference(pcm, sample_rate)`、`process_mic(pcm, sample_rate)`、`reset()`；
   - 需要明确采样率（8k/16k/48k 内部处理）、帧长（通常 10/20ms）、单/双声道、时钟与缓冲；当前 `PlaybackController` 的 `TTSChunk` 往往是 100ms 分片，AEC 适配器内部要再做 reframe/ring buffer。
3. **半双工兜底**（AEC 不可用或质量不达标）
   - 使用现有 `EchoCoordinator(mode="half_duplex")`，播放中及 `echo_tail_ms` 内静音门控 ASR；
   - 需要业务接受“播放期间不能语音打断”或由硬件/网关提供打断信号。

### 电话网关播放器 sink 契约

实现 `AudioSink`（`write(chunk)` / `stop()`）前要先确认：

- 网关接入协议：SIP/RTP、WebRTC、厂商 WebSocket/SDK、模拟话机卡；
- 音频格式：8k G.711 A-law/μ-law、16k PCM16、Opus、声道数、帧长 20–60ms、payload type；
- 参考信号 tap 点：TTS PCM、编码后码流、声卡/网关实际播放环回，优先用“实际送往线路的播放信号”做 AEC reference；
- 队列与打断语义：
  - `write` 是阻塞播放、入队异步播放还是网络发送？
  - `stop()` 必须能清空网关侧/本地 jitter buffer 中尚未播放的音频，还要能打断阻塞中的 `write` 或至少保证当前 chunk 尽快结束；
  - `stop()` 是否幂等、线程安全，是否有确认 ack？
- 网络与缓冲参数：jitter buffer、重连、丢包、超时、背压；
- 测试环境：可用测试号段/测试 SIP trunk/软电话/回环线路，避免影响真实用户。

## 2. 统一音频时钟与播放参考信号

真实 AEC 对**参考信号与 mic 信号的时序和增益**非常敏感，需要提前准备：

- 采样率转换链路上报清楚：TTS 模型 24k（CosyVoice）→ 会话 8k/16k → 网关编码；参考信号最好取最终实际播出的等价 PCM；
- 固定帧长对齐：把 `TTSChunk` 切成 AEC 需要的 10/20ms 帧，并维护跨 chunk 的余数缓冲；
- 时间戳与序号：每帧/每 chunk 记录单调时钟时间、`turn_id`、`segment_index`、`chunk_index`、播放队列时间/RTP timestamp；
- 播放队列延迟：sink 入队到真正播出的延迟要可观测，否则 AEC 延迟估计和打断时延都会失真；
- AEC reset 时机：新 turn 开始、取消播放、网关重连、采样率变化时如何 reset；避免上一轮残留 reference 被当成本轮回声；
- 音量/增益：TTS volume、网关增益、麦克风增益要校准，双讲时不能削掉用户语音；
- 回声尾音：定义 `echo_tail_ms`（现默认 200ms，实际按房间/网关/线路测），半双工和 AEC 后置门控都用得上。

## 3. 系统协同与线程模型准备

当前 `PlaybackController.play_generation()` 是同步循环，真实通话需要明确：

- 谁负责实时 mic 采集线程、谁负责播放线程、谁负责 ASR 推理线程；
- 推荐链路：`mic 采集 → EchoCoordinator.process_mic/route_mic_frame → ASRStream → partial/final → feed_asr_result/网关事件 → PlaybackController.request_barge_in()`；
- 打断决策策略：
  - ASR partial 触发还是 final 触发？（当前 `EchoCoordinator.feed_asr_result()` 两者都会触发，可加置信度阈值 `min_barge_in_confidence`）
  - 网关 VAD/DTMF/人工坐席事件是否直接调用 `request_barge_in()`；
  - 半双工模式下 ASR 被门控，是否只允许外部信号打断；
- 并发与状态安全：
  - 同一 session 的对话状态写入仍需串行；迟到的工具结果继续依赖状态层乐观锁丢弃；
  - `PlaybackController.request_barge_in()` 已线程安全，但 `sink.write()` 阻塞时 `stop()` 只能在当前 `write` 返回后执行，真实网关 sink 应支持异步入队/可中断 stop，或把输出 chunk 切小；
- 打断后流程：是否立刻把用户 final 交给 `Orchestrator`、是否记录打断位置审计、是否恢复/关闭当前任务；
- 异步化：是否给 `PlaybackController` 增加异步播放接口或运行在独立线程，避免阻塞事件循环。

## 4. 为时延评测提前埋点

当前 `PlaybackResult.events` 有状态和位置，但缺少统一单调时间戳。建议先补/约定以下埋点：

- 用户语音起始时间（mic VAD onset 或网关 VAD 事件）；
- ASR partial / final 产生时间与到达时间；
- `request_barge_in()` 调用时间、当前 segment 的 `atomic` 标记；
- 播放循环检测到打断的时间（chunk 边界/atomic 句末）；
- `TTSStream.cancel()` 发送/确认时间；
- `AudioSink.stop()` 调用时间与网关确认时间；
- 线路/播放端最后一帧实际播出时间（网关回执、RTP 时间戳、回环录音切点）。

建议明确指标与验收阈值（与产品/业务先定）：

| 指标 | 定义 |
|---|---|
| 打断检测时延 | 用户语音起始 → barge-in 请求产生 |
| 停止响应时延 | barge-in 请求 → 最后音频实际停止 |
| 原子句违规率 | `atomic=true` 分句被截断的比例（目标必须为 0） |
| 延迟原子句完成时延 | atomic 句剩余播放时长 |
| 误打断率 | 自播回声/噪声导致的错误打断 |
| 漏打断率 | 用户明确插话但未停止 |
| 双讲 ASR 质量 | 播放期间用户语音的 WER/CER、实体准确率 |
| AEC 指标 | ERLE、残余回声、收敛时间、reset 后恢复时间 |
| 音频质量 | 断点/咔哒声、截断位置、MOS/主观可听性 |

建议同时记录 p50/p95/p99，而不是只看平均值。

## 5. 评测数据与测试环境准备

- **回声仿真**：
  - 用已有 TTS 输出（Mock/真实）经软件回声信道注入 mic：延迟、增益、卷积房间冲激响应、G.711 编解码非线性、噪声、丢包；
  - 搭建真实声学回环（扬声器→麦克风/话机）或测试 SIP 线路，覆盖不同音量、距离、房间混响。
- **用户插话集**：
  - 长短插话（“等一下”“我先问别的”“查另一张卡”）、不同置信度 partial/final；
  - 覆盖打断位置矩阵：`atomic=false` 分句内、`atomic=true` 分句内、分句间隙；
  - 覆盖回声残留下的弱语音、双讲、背景噪声。
- **场景矩阵**：
  - Echo 模式（`aec`/`half_duplex`/`passthrough`）× 编码（8k G.711 / 16k PCM/Opus）× 网络抖动 × turn 长度 × 并发会话数；
  - 每个场景重复足够次数（如每格 ≥ 50–100 次）才能看 p95/p99。
- **评测工具**：
  - 可重复的脚本化回放器 + 时间轴注入（在指定 chunk/segment 时刻注入用户语音）；
  - 回环录音/抓包（RTP/WS 帧）与时间戳对齐工具；
  - 自动化回归：输出 `PlaybackResult`、事件时间线、音频切片、指标 CSV/JSON；
  - 建议在现有 `tests/test_playback.py` 之外新增真实 AEC/gateway 的集成测试和长时间稳定性/并发测试。

## 6. 工程与合规前置项

- 确定软件 AEC 库选型与许可（WebRTC AEC3 / speexdsp 等），确认真实时 CPU 占用与实时线程优先级；
- 确认网关/运营商侧码流、回声处理、录音与转写数据的存储/脱敏/告知要求；
- 准备测试账号、SIP trunk/号码、网络白名单、防火墙端口和可回滚配置开关；
- 配置文件化：AEC 模式、尾音时长、采样率/帧长、网关地址/凭据（用环境变量或密钥管理，不进仓库）、打断阈值、是否允许半双工；
- 观测告警：TTS 取消率、打断成功率、AEC ERLE/降级次数、播放队列积压、ASR 在播放期误识别率、p95 打断时延。

## 建议的落地顺序

1. 先定 AEC 归属（网关 vs 本机 vs 半双工）和网关音频/停止语义；
2. 做 `TelephonySink` 与 `EchoCanceller` 适配器 + 时间戳/reframe 层，先用回环/仿真环境跑通；
3. 给播放与状态事件补单调时间戳，搭脚本化打断评测台；
4. 用仿真回声数据集跑通 `aec`/`half_duplex`/`passthrough` 三模式对比，确认误打断/原子句不截断；
5. 上真实网关/话机做声学回环和真实线路压测，输出 p50/p95/p99 报告；
6. 最后再扩并发、长时稳定性与线上监控，按指标决定默认用 AEC 还是半双工兜底。
