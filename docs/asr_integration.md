# ASR 接入准备与改造指南

> 适用于当前代码分支 `dev_zhengfu_20261222`（`dialog_brain/` 四层架构）

接入 ASR 前，需要准备的内容可分为**外部资源**和**仓库内改造**两部分。

## 一、外部资源准备

### 1. 明确接入形态

- 金融客服一般使用**流式 ASR**：WebSocket/gRPC 长连接，返回 partial + final；支持 VAD 断句、句末时间戳、词/句置信度。
- 决定是否允许“用户打断（barge-in）”：这会影响 TTS 与状态层异步结果的配合方式。

### 2. 供应商与账号

- 选择厂商（如火山引擎、讯飞、阿里、腾讯等），购买服务，获取 `appId / apiKey / secret / endpoint`。
- 确认配额与并发（每通电话一条长连接）、超时、重连策略、计费方式。
- 合规：客户录音授权、数据加密与留存策略、脱敏与审计要求（与 `state.event_log` 的审计目标一致）。

### 3. 音频参数约定

- 采样率（电话场景常 8k 或 16k）、编码（PCM/Opus）、声道、帧长（20–40ms）。
- 是否需要标点恢复、ITN（数字规整）开关、热词/定制词表、静音断句时长。
- 这些参数决定转写文本长什么样，进而影响现有槽位正则。

### 4. 领域词表与同音修复

- 上游热词：`尾号 / 账单 / 挂失 / 额度 / 退款 / 订单号` 等金融客服词汇。
- 下游修复表：扩充 `dialog_brain/nlu.py` 的 `ASR_WORD_REPAIRS`（如同音错字）。
- ⚠️ 当前 `repair_asr()` 依赖**等长替换**来保证槽位 `span` 不失效（`帳單→账单` 均为 2 字）；新词条必须等长，否则要重构 span 重新映射逻辑。
- 数字输出约定：
  - 卡号：现有正则同时支持中文数字和阿拉伯数字（`五六七八` / `5678`）。
  - 金额：L1 正则目前只解析阿拉伯数字（`300元`）；如果 ASR 输出“三百元”，需要补中文金额解析或交给 LLM 理解层处理。

### 5. 标注音频测试集

- 覆盖场景：查询账单、切换主体、多轮澄清、退款、挂失、低置信/噪声/口音/语速。
- 每条音频标注：期望转写、期望 `SemanticFrame`、期望动作与答案。
- 评测指标：WER/CER、意图/槽位准确率、端到端任务成功率、延迟 p50/p95、打断响应时间。现有 `dialog_brain/evaluation.py` 可直接复用——把 ASR 转写文本作为 `TurnSpec.text` 输入。

## 二、当前代码需要改造的点

现有四层核心（`UnderstandingLayer.understand(text, summary, turn_id)` 和 `Orchestrator.handle_turn(text)`）接收的仍是纯文本字符串，因此接入 ASR 需要补一层薄适配：

### 1. 新增 `dialog_brain/asr.py` 适配层

- 定义 `ASRResult`（`text`, `confidence`, `is_final`, `turn_id`, 可选时间戳）和流式接口 Protocol。
- 只把 **final** 结果送进 `Orchestrator`；partial 仅用于前端展示/抢话判断，不进 NLU，避免中间态污染状态。
- 提供一个 Mock ASR（文本回放）用于本地测试。

### 2. 修改传入参数

- `handle_turn` 改为接收结构化 ASR 结果（或新增 `handle_asr_result`）。
- `UnderstandingLayer.asr_confidence` 目前是构造时固定值，需要**按轮传入**；低置信度时利用现有 `ambiguity` 机制走“请再说一遍 / 澄清 / 转人工”策略（当前 `low_confidence` 只检查意图置信度，尚未接 ASR 置信度）。

### 3. 打断与异步

- 生成层已输出 `segments` 和 `atomic` 标记：TTS 只允许在 `atomic=false` 的分句处被打断，金额/日期/尾号句必须播完。
- 打断后若上一轮工具结果迟到，现有 `state_layer.apply_tool_result()` 的乐观锁（比对派发时的 `version`）会直接丢弃 `stale_tool_result_dropped`，这块无需重做。
- 但 `Orchestrator` 目前是同步调用，真正流式接入时需要外层异步事件循环承载工具调用与 TTS 播放，同一 session 仍需串行写状态。

### 4. 会话标识

- 将通话/会话 ID 传入 `DialogueState.session_id`，便于把 ASR 音频、事件日志 `event_log`、`TurnResult.trace`、工具调用记录串成审计链。

## 三、建议的接入顺序

1. **已完成**：先写 Mock ASR 适配器跑通现有测试与评测；
   - `dialog_brain/asr.py`：`ASRResult`、`ASRStream` Protocol、`MockASR`（脚本化 partial/final 回放）
   - `Orchestrator.handle_asr_result()`（只消费 final）、`consume_asr_stream()`
   - `UnderstandingLayer.understand(..., asr_confidence=...)` 支持逐轮 ASR 置信度
   - `python3 asr_demo.py`、`tests/test_asr.py`（12 个测试）
2. 接入一家厂商的流式 final 结果，落 `ASRResult`；
3. 接入逐轮 `asr.confidence` 与低置信策略；
4. 补热词、同音修复词表（等长）和中文数字/金额支持；
5. **已完成协调层**：`dialog_brain/playback.py` 的 `PlaybackController` + `EchoCoordinator` 实现 barge-in 与 TTS `atomic` 联动：AEC 模式将 ASR partial/final 经 `feed_asr_result()`（或 `route_mic_frame()`）转为打断请求，播放参考信号送 AEC；半双工模式在播放中静音门控 ASR 输入；剩余：真实 AEC/网关接入与音频级打断时延评测。

---

确定具体 ASR 厂商后，可按其接口协议实现 `asr.py` 适配器与流式接线。

---

## 四、第 2 步能否接入自研 ASR 模型

**可以。** `asr.py` 适配层面向的是**接口契约**，不关心上游服务由厂商提供还是自研。接入顺序中的第 2 步“接入一家厂商的流式 final 结果，落 `ASRResult`”，本质上是“让 ASR 产出符合 `ASRResult` 的 final 结果”；自研模型完全可以替代厂商 ASR，前提是它对外暴露的能力和现有架构对得上。

### 1. 输出契约（最关键）

适配器需要能拿到并填充：

- `text`：final 转写文本
- `confidence`：句级置信度（由 token logprob 校准而来，越准越好），用于低置信澄清/复述
- `is_final`：区分 partial / final
- `turn_id` / `session_id`：与会话状态对齐
- 可选：时间戳、词级置信度、VAD 句末点

### 2. 推理形态

- 理想是**流式推理**（WebSocket/gRPC/HTTP chunked），支持 VAD 断句和句末 final，才能满足打断（barge-in）与首响预算。
- 如果自研模型目前只有**离线/整段转写**能力（上传音频 → 返回文本），也能接，但只能做非实时或半双工；要做打断和流式体验，需要补 VAD + 分片流式推理，或者采用混合方案（厂商流式出 final + 自研模型做领域重打分/纠错）。

### 3. 文本格式与现有正则的兼容

现有 L1 规则对文本有假设，自研 ASR 若输出标点/空格/数字写法不同，需要在适配器里清洗或调整正则：

- 卡号：`尾号/后四位/卡号` 后需是连续 4 位数字或中文数字（`尾号，五六七八` 这种中间插标点会不匹配）
- 订单号：`订单号/单号` 后连续字母数字（6 位以上）
- 金额：L1 目前只认阿拉伯数字（`300元`）；中文数字金额需补解析或交给 LLM 层
- 中文数字 / 阿拉伯数字都支持卡号；ITN 开关要和适配器/修复表约定一致

### 4. 领域适配能力

- 热词/偏置词表：`尾号 / 账单 / 挂失 / 额度 / 退款 / 订单号` 等
- 金融/电话场景（8k/16k、噪声、口音）的训练或微调
- 下游 `repair_asr()` 同音修复仍可叠加，但**必须保持等长替换**，否则会破坏槽位 `span`

### 5. 工程与运维

- 部署资源（GPU/CPU）、并发流数、单流显存/延迟（首字延迟、final 延迟 p50/p95）
- 超时、断连重连、限流、模型版本管理
- 监控指标：WER/CER、空结果率、置信度分布、超时率
- 高可用：可保留一个厂商 ASR 作为 fallback（适配层接口一样，切换成本很低）
- 合规优势：自研可私有化部署，录音与文本不出域，更符合金融数据要求

### 6. 对当前代码的影响

不需要改四层架构，只需要：

1. 新增 `SelfHostedASRAdapter` 实现同一套 `ASRResult` / `ASRStream` Protocol
2. 在 `Orchestrator` / `UnderstandingLayer` 按前面文档的改造点接收逐轮 `ASRResult` 与 `confidence`
3. 用标注音频集复用 `dialog_brain/evaluation.py` 跑 WER/槽位/端到端指标

也就是说，接入顺序第 2 步可写成：**“接入自研 ASR 的流式 final 结果（或离线转写），落 `ASRResult`”**——和第 2 步原表述是等价的，只是把“一家厂商”换成“自研服务”，协议对齐后上层无感知。
