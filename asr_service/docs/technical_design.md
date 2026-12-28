# 自研 ASR 模块服务技术方案

> 适用场景：金融电话客服实时语音识别（8k/16k 电话音频）
> 对接对象：`dialog_brain` 四层对话大脑（分支 `dev_zhengfu_20261222`）
> 状态：方案设计阶段；文中指标为**建议目标**，尚未实测

---

## 1. 背景与目标

`dialog_brain` 已定义 ASR 适配契约（`dialog_brain/asr.py`）：

- `ASRResult`：`text`、`confidence`、`is_final`、`turn_id`、`session_id`、`timestamps`、`provider`
- `ASRStream`：`start(session_id)` / `push_audio(chunk)` / `finish_stream()` / `close()`
- 编排层只消费 `is_final=True` 的结果；partial 仅用于前端展示与打断判断（`Orchestrator.handle_asr_result`）

自研 ASR 模块服务的目标：

1. **实时流式识别**电话语音，输出 partial/final、句级置信度与时间戳；
2. 针对金融客服领域优化：卡号尾号、金额、日期、订单号、业务术语（账单/挂失/额度/退款/进度）；
3. 私有化部署满足金融数据合规（音频与文本不出域）；
4. 通过实现 `ASRStream` 协议无缝替换厂商 ASR，上层四层对话大脑无需改动。

---

## 2. 需求与指标（建议目标）

| 维度 | 指标 | 建议目标 |
|---|---|---|
| 识别准确率 | 通用电话测试集 CER | ≤ 8%（视数据与基线实测调整） |
| 识别准确率 | 金融客服领域测试集 CER | ≤ 6% |
| 关键实体 | 卡号后 4 位 / 金额 / 订单号 / 日期 准确率 | ≥ 98% |
| 热词 | 领域热词召回率 | ≥ 95% |
| 延迟 | 首 partial 延迟（音频到文本上屏） | ≤ 300ms（p95） |
| 延迟 | 句末 final 延迟（VAD 判停后） | ≤ 300ms（p95） |
| 延迟 | 端到端首响（含 DialogMind 决策/生成） | 尽量落在 800ms 预算内 |
| 断句 | VAD 判停延迟 / 误切率 | 判停 500–800ms 可调；误切率待测 |
| 吞吐 | 单 GPU 并发流数 / 实时率 RTF | 按模型规模压测确定，RTF < 0.5 |
| 可用性 | 服务 SLA / 断线重连 | 99.95%，断线 1 次自动重连 |
| 合规 | 音频/文本数据 | 私有化部署，默认不落原始音频；日志脱敏 |

---

## 3. 总体架构

```
 电话网关 / SIP / WebRTC / 录音流
            │  8k/16k PCM16 / Opus
            ▼
 ┌──────────────────────────── 接入网关 ────────────────────────────┐
 │ 协议解析（WebSocket / gRPC）、鉴权、限流、音频重采样、分帧 20ms     │
 └───────────────┬──────────────────────────────────────────────────┘
                 │ 音频帧 + 会话元数据（session_id, turn_id, 热词开关等）
                 ▼
 ┌──────────────────────── 流式 ASR 服务（GPU 推理） ────────────────┐
 │  ① 前端：重采样/预处理 → Fbank 特征（25ms 窗 / 10ms 移）
 │  ② VAD / Endpointing：语音活动检测 + 静音判停
 │  ③ 声学模型：流式 Conformer / Zipformer（chunk + lookahead）
 │  ④ 解码：CTC / Transducer beam search + n-gram LM + 热词偏置
 │  ⑤ 后处理：标点恢复、ITN（可配）、领域修正、置信度校准、时间戳
 │  ⑥ 会话状态：partial 缓存、句末 final、超时/重连清理
 └───────────────┬──────────────────────────────────────────────────┘
                 │  partial / final（ASRResult 等价结构）
                 ▼
 ┌──────────────────────── DialogMind 适配层 ───────────────────────┐
 │  SelfHostedASRAdapter（实现 ASRStream）
 │    └─ Orchestrator.handle_asr_result() → ①理解层 ②状态 ③决策 ④生成
 └──────────────────────────────────────────────────────────────────┘
```

### 3.1 模块划分（建议）

| 模块 | 职责 |
|---|---|
| `audio_gateway` | 音频接入、协议解析、重采样、分帧、鉴权、流控 |
| `vad` | 语音活动检测、首尾点检测、静音判停、可选降噪 |
| `feature` | Fbank 特征提取（与训练一致） |
| `acoustic_model` | 流式声学编码器 + CTC/Transducer head |
| `decoder` | beam search / greedy、LM 融合、热词偏置、时间戳对齐 |
| `postprocess` | 标点/ITN 开关、领域词修正、置信度校准 |
| `session_manager` | 流会话生命周期、partial/final 状态、超时清理 |
| `serving` | 推理加速（ONNX Runtime / TensorRT / Triton）、并发调度、监控 |
| `adapter` | 面向 DialogMind 的 `ASRStream` 实现 |

---

## 4. 模型方案

### 4.1 架构选型

推荐 **流式 Conformer / Zipformer Transducer**（或流式 Paraformer/CTC 作为轻量基线）：

- 编码器：Conformer block（卷积 + 自注意力），支持 chunk-based streaming（固定左上下文 + 有限 lookahead）；
- 解码器：
  - **RNN-T / Transducer**：适合流式、联合建模声学与语言，天然支持 partial；
  - 备选 **CTC + Attention rescoring**：训练简单、推理快，非流式/半流式精度高；
- 参数规模：先做 30M–80M 级流式模型满足延迟与并发，再视 CER 决定是否加大/蒸馏；
- 多条件训练：同一模型训练多种 chunk/lookahead 配置，线上按延迟预算切换。

### 4.2 音频前端

- 采样率：电话 8kHz（必要时重采样到 16kHz 由模型层统一处理）；单声道 PCM16；
- 帧长 20ms，送入特征提取；
- Fbank：80 维（或 40 维），25ms 窗、10ms 帧移；训练/推理特征流水线必须版本一致；
- 可选：回声消除/降噪由电话网关负责，ASR 前端只做轻量去直流与归一化，避免双重处理漂移；
- 分帧与 chunk：chunk 大小与 lookahead 作为在线配置（如 320–640ms 级）在延迟与精度间调优。

### 4.3 解码与领域适配

- 解码：Transducer beam search（线上小 beam）或 greedy；支持 n-gram LM 融合（金融领域语料构建）；
- **热词/上下文偏置**：
  - 热词表：`尾号、账单、挂失、额度、退款、订单号` 等；
  - 方式：CTC prefix 偏置 / 注意力上下文注入 / 解码图加权的组合；
  - 热词可热更新，按会话下发；
- **领域修正**：对关键实体（卡号/金额/订单号）做后处理校验与同音纠错，但需与 DialogMind `nlu.repair_asr()` 分工，避免重复修改破坏 span；
- **标点与 ITN**：
  - 作为独立可配后处理开关；
  - 注意下游 L1 规则对文本的假设：卡号/订单号/金额片段不应被标点截断；
  - 推荐默认输出“纯文本 + 可选标点”，金额输出约定与 DialogMind 对齐（现有 L1 金额仅解析阿拉伯数字，如“300元”）；
- **置信度**：
  - 由 token logprob 聚合为句级置信度，经过校准（温度缩放/isotonic）后输出 0–1；
  - 供 DialogMind 后续低置信策略（澄清/复述/转人工）使用；
- **时间戳**：输出句级起止时间，可选词级对齐，便于与录音审计关联。

### 4.4 训练数据与流程

- 数据来源：中文电话客服通用语料 + 金融客服领域语料（脱敏合规前提下）；合成数据可用 TTS 生成多样文本；
- 数据增强：电话编解码（G.711/G.729）、噪声/混响/音量/语速扰动、模拟信道；
- 文本归一化：训练文本与线上输出格式（阿拉伯数字 / 中文数字、单位）需统一规范；
- 训练目标：Transducer loss（辅以 CTC loss 稳定训练）；多任务可选（热词/域分类）；
- 模型迭代：版本号 + 评测集回归 + 灰度发布；保留旧版本模型便于回滚。

---

## 5. 服务接口设计

### 5.1 流式 WebSocket 协议（建议）

**连接**：`wss://<host>/v1/asr/stream`，握手带鉴权 token 与 `session_id`。

**客户端 → 服务端**：

1. 首帧 JSON 配置：
   ```json
   {
     "session_id": "s_abc",
     "sample_rate": 8000,
     "encoding": "pcm_s16le",
     "language": "zh-CN",
     "hotwords": ["尾号", "账单", "挂失"],
     "enable_punctuation": false,
     "enable_itn": true
   }
   ```
2. 后续二进制帧：20–40ms 音频数据；结束用 JSON `{"type": "eos"}` 或关闭帧。

**服务端 → 客户端**（JSON 文本帧，或 JSON + 二进制混发）：

```json
{
  "type": "partial",
  "session_id": "s_abc",
  "turn_id": "asr_t1",
  "text": "查一下尾号五六",
  "confidence": 0.52,
  "is_final": false,
  "timestamps": []
}
```

```json
{
  "type": "final",
  "session_id": "s_abc",
  "turn_id": "asr_t1",
  "text": "查一下尾号五六七八那张卡本期账单",
  "confidence": 0.93,
  "is_final": true,
  "timestamps": [{"start_ms": 0, "end_ms": 2600}]
}
```

**gRPC 备选**：双向流 `StreamingRecognize`，请求流发送配置 + 音频帧，响应流返回 partial/final；适合内部服务间调用。

**离线批量接口**：HTTP `POST /v1/asr/transcribe` 上传音频，返回整段文本 + 置信度 + 时间戳（用于评测、回放、审计补录）。

### 5.2 语义约定

- `turn_id` 由服务端按 VAD 句末生成，或由调用方传入并透传；
- 每次 VAD 判停产生一个 `final`；同一句可产生多个 `partial`；
- 连接异常关闭时服务端清理会话；客户端重连需新会话或断点续传（建议首期直接开新会话并做端到端重放）；
- 超时：无音频帧超过 N 秒（如 10s）自动 finalize 并关闭；
- 错误码：鉴权失败、音频格式错误、模型不可用（可转 fallback 厂商 ASR）、并发超限。

### 5.3 与 DialogMind 对接

实现 `DialogMind` 侧的 `ASRStream` 适配器（建议目录 `dialog_brain/asr_self_hosted.py` 或独立适配包）：

- WebSocket 收到结果 → 构造 `ASRResult(text, confidence, is_final, turn_id, session_id, timestamps, provider="self_hosted")`
- 调用 `Orchestrator.consume_asr_stream(stream, audio_chunks)`（现有 Mock 已验证同一路径）
- 现有 `handle_asr_result()` 会忽略 partial、只处理 final；
- `UnderstandingLayer.understand(..., asr_confidence=result.confidence)` 已支持逐轮置信度透传；
- 文本格式需满足现有规则假设（详见 `docs/asr_integration.md` 第 2 节）：
  - 卡号：`尾号/后四位/卡号` 后连续 4 位中文或阿拉伯数字；
  - 订单号：`订单号/单号` 后连续字母数字（6 位以上）；
  - 金额：阿拉伯数字 + `元/块`（中文金额 L1 暂不支持，可扩展解析或交由 LLM 层）；
  - 下游 `repair_asr()` 同音修复依赖等长替换，如接入后需扩充词表必须保持等长。

---

## 6. 部署与运维

### 6.1 部署形态

- Kubernetes 私有化部署：接入网关（CPU）+ 推理服务（GPU，按并发扩缩容）；
- 推理加速：ONNX Runtime / TensorRT / Triton，模型常驻显存；
- 会话粘性：同一通电话的音频帧路由到同一推理 worker（保证流式状态一致）；
- 模型版本管理：目录/镜像版本化，支持灰度与快速回滚。

### 6.2 容量估算（方法）

```
所需 GPU 数 ≈ 峰值并发流数 / 单 GPU 可承载流数
单 GPU 可承载流数 = 压测得到（受模型大小、chunk/lookahead、RTF 影响）
```

- 需压测指标：单流 RTF、单 GPU 并发流数、显存占用、p95 延迟随并发变化曲线；
- 预留 30% 余量应对突发与滚动发布。

### 6.3 可观测性

- 指标：活跃流数、RTF、partial/final 延迟 p50/p95/p99、空结果率、断连率、GPU 利用率、显存、错误码分布；
- 日志：默认仅记录元数据（session_id、时长、置信度、耗时）；原始音频默认不落盘，如需排障采样需审批与脱敏；
- 告警：final 延迟超标、错误率上升、GPU 不可用、并发接近上限。

### 6.4 安全与合规

- 传输 TLS / 服务间 mTLS；鉴权 token 校验；
- 音频与转写文本不出内网；日志脱敏，访问受控；
- 模型与数据版本可追溯，满足金融审计要求。

---

## 7. 评测方案

### 7.1 数据集

- 通用中文电话测试集（噪声/口音/语速覆盖）；
- 金融客服领域黄金集（与 DialogMind 评测场景对齐：查账、主体切换、澄清、退款、挂失等）；
- 关键实体专项集：尾号 4 位、金额、日期、订单号、业务术语；
- 热词专项集与低置信/噪声边界集。

### 7.2 指标

| 类别 | 指标 |
|---|---|
| 识别 | CER / WER、句级准确率、热词召回率、关键实体准确率 |
| 延迟 | 首 partial 延迟、VAD 判停延迟、final 延迟（p50/p95/p99） |
| 稳定 | RTF、单 GPU 并发流数、断连重连成功率、空结果率 |
| 置信度 | 校准误差 ECE、按置信度分桶的准确率曲线（用于确定 DialogMind 阈值） |
| 端到端 | 转写文本喂入 `eval_demo.py` / `dialog_brain/evaluation.py`：意图/槽位/动作/生成指标与任务成功率 |

### 7.3 验收方式

- 离线：测试集 CER、实体准确率、置信度分桶报告；
- 在线/仿真：录制音频回放压测延迟与并发，验证与 DialogMind 联调（含打断、重连、超时）；
- 灰度：小流量对比自研 vs 厂商 ASR 的端到端任务成功率与首响延迟。

---

## 8. 里程碑规划

| 阶段 | 内容 | 产出 |
|---|---|---|
| 0（已完成） | DialogMind 侧 ASR 契约与 Mock ASR 适配 | `dialog_brain/asr.py`、`asr_demo.py`、测试 |
| 1（骨架已完成） | 离线模型基线 + 评测流水线 | 已实现 Fbank/CTC 解码/置信度校准/后处理/脚本与 ONNX 后端；真实模型训练与 CER 报告待做 |
| 2（MVP 已完成） | 流式服务 MVP（WebSocket + VAD + partial/final + 置信度） | 已实现 `asr_service/src/asr_service/`：引擎、WS/HTTP 服务、`DialogMindASRStream`、24 个测试 |
| 3（部分完成） | 领域优化（热词、n-gram LM、同音修正、标点/ITN 开关） | 已接入 FunASR `paraformer-zh-streaming` 真实流式模型（`backends/funasr.py`、`configs/funasr.json`、`scripts/funasr_smoke.py`）；热词偏置与领域评测待做 |
| 4 | 低置信策略联调、barge-in + TTS atomic 联动 | 端到端音频流演示 |
| 5 | 压测、灰度、监控告警、回滚与厂商 fallback | 上线运行方案 |

---

## 9. 风险与应对

| 风险 | 影响 | 应对 |
|---|---|---|
| 电话场景噪声/口音导致 CER 不达标 | 意图/槽位错 | 领域数据增强、微调、LM 与热词融合 |
| 流式延迟超出预算 | 首响变慢 | chunk/lookahead 调优、模型蒸馏、量化、GPU 加速 |
| 同音字/数字格式与下游规则不一致 | 槽位漏抽 | 约定输出格式 + 下游正则/解析扩展 + 评测卡口 |
| 置信度不校准 | 低置信策略失效 | 温度缩放/isotonic 校准，按分桶评估 |
| GPU 资源不足/并发超限 | 服务降级 | 容量规划、限流、弹性扩容、保留厂商 ASR fallback |
| 自研模型效果不稳定 | 线上体验波动 | 黄金集回归、灰度对比、快速回滚、双路兜底 |
| 合规风险 | 不可上线 | 私有化、不落原始音频、脱敏审计、权限最小化 |

---

## 10. 目录规划（`asr_service/`）

```
asr_service/
  docs/technical_design.md   # 本方案
  README.md                  # 模块说明
  src/                       # 待实现：前端、VAD、模型、解码、服务、适配器
  configs/                   # 待实现：模型配置、热词表、部署配置
  tests/                     # 待实现：单测、集成测试、音频评测
  scripts/                   # 待实现：导出/量化/压测/评测脚本
```
