# 自研 TTS 模块服务技术方案

> 适用场景：金融电话客服实时语音合成（8k/16k 电话音频）
> 对接对象：`dialog_brain` 生成层 `GenerationResult` / `TTSStream` 契约（`dialog_brain/tts.py`）
> 状态：方案设计阶段；文中指标为**建议目标**，尚未实测

---

## 1. 背景与目标

`dialog_brain` 已完成 TTS 侧契约与 MockTTS（`dialog_brain/tts.py`）：

- `TTSChunk`：`audio`（PCM16）、`is_final`、`segment_index`、`turn_id`、`text`、`atomic`、`sample_rate`、`provider`、`timestamps`
- `TTSStream`：`start(turn_id, sample_rate, voice)` / `synthesize_segment(segment_index, text, atomic)` / `finish()` / `cancel()` / `close()`
- `synthesize_generation()`：把 `GenerationResult.segments` 逐段送入 TTSStream，透传 `atomic`/`turn_id`/`segment_index`

自研 TTS 模块服务的目标：

1. **实时流式合成**：逐段输入文本、流式输出音频分片，首包延迟满足对话首响预算；
2. **金融客服域适配**：金额、费率、日期、卡号尾号、业务术语读音准确，客服音色自然；
3. **电话音频适配**：8k/16k PCM16 / Opus / G.711 输出；
4. **支持打断（barge-in）**：可取消当前 turn 后续合成，并遵守 `atomic` 句不可打断的播放约束；
5. **私有化部署**：满足金融数据不出域与合成语音合规要求；
6. 通过实现 `TTSStream`（远程适配器）无缝接入对话大脑，上层四层架构无需改动。

---

## 2. 需求与指标（建议目标）

| 维度 | 指标 | 建议目标 |
|---|---|---|
| 首包延迟 | TTFB（收到首段文本到首个音频包） | ≤ 200–300ms（p95） |
| 整句延迟 | 单句合成完成时间 | 满足端到端首响 ≤ 800ms 预算 |
| 合成速度 | RTF（GPU 单流） | < 0.5（并发下按压测） |
| 音频质量 | 人工可听性 / MOS | 自然流畅、无明显机械感（人工盲测达标） |
| 读音准确 | 发音测试集（金额/费率/尾号/日期/术语） | ≥ 99% |
| 文本理解 | 数字/单位/多音字特殊读法 | 与 `speech.py` 规则一致，不二次 TN 导致错读 |
| 打断 | 取消响应延迟（收到 cancel 到停止出音频） | ≤ 100ms |
| 并发 | 单 GPU 并发流数 / 服务并发 | 压测确定，预留 30% 余量 |
| 可用性 | 服务 SLA / 断线重连 | 99.95% |
| 合规 | 音频与文本 | 私有化部署、数据不出域，合成语音审计可追溯 |

---

## 3. 总体架构

```
 DialogMind GenerationResult（已口语化 segments + atomic + fact_bindings）
            │  TTSStream / WebSocket
            ▼
 ┌──────────────────────────── 接入网关 ────────────────────────────┐
 │ 协议解析（WS/HTTP）、鉴权、限流、会话与 turn/segment 管理、取消控制   │
 └───────────────┬──────────────────────────────────────────────────┘
                 │ 逐段落文本 + 采样率/音色/语速 + segment_index
                 ▼
 ┌──────────────────────── 流式 TTS 服务（GPU 推理） ────────────────┐
 │  ① 文本前端：规范化守卫 → 分词 → 拼音/G2P → 多音字词典 → 韵律预测   │
 │  ② 声学模型：流式/分块合成（FastSpeech/VITS 类或 Flow-Matching/LLM 类）│
 │     支持按句/短句增量合成、说话人音色、语速/音高控制                   │
 │  ③ 声码器：HiFi-GAN / iSTFTNet 等，支持流式 overlap-add                │
 │  ④ 音频后处理：重采样到 8k/16k、PCM16/Opus/G.711 编码、分片 20–100ms   │
 │  ⑤ 会话状态：turn_id/segment_index 映射、缓存、cancel 中止与资源清理   │
 └───────────────┬──────────────────────────────────────────────────┘
                 │ TTSChunk 流（audio + is_final + atomic/turn/segment）
                 ▼
 ┌──────────────────────── DialogMind 适配与播放控制 ───────────────┐
 │ RemoteTTSStream（实现 TTSStream）                                  │
 │   └─ PlaybackController：按 segment 播放、遵守 atomic、支持打断/取消   │
 │        └─ 与 ASR 半双工/AEC 回声协同                                │
 └──────────────────────────────────────────────────────────────────┘
```

### 3.1 模块划分（建议）

| 模块 | 职责 |
|---|---|
| `text_frontend` | 规范化守卫（不做数字 TN）、分词、G2P、发音词典、韵律/停顿预测 |
| `acoustic_model` | 文本 → 声学特征/声码器输入（流式/分块，多音色、语速控制） |
| `vocoder` | 声学特征 → 波形（流式 overlap-add） |
| `audio_post` | 重采样、编码（PCM16/Opus/G.711）、分片、时间戳 |
| `session_manager` | turn/segment 生命周期、取消、缓存、超时清理 |
| `serving` | 推理加速（ONNX Runtime / TensorRT / Triton）、并发调度、监控 |
| `adapter` | 面向 DialogMind 的 `TTSStream` 远程/进程内实现 |

---

## 4. 模型方案

### 4.1 文本前端

- **规范化守卫**：DialogMind 生成层文本已经过 `speech.py` 口语化（“一千一百五十元整”“十二月二十五号”“尾号五六七八”“万分之五”），文本前端**不得再次做数字/单位归一化（TN）**，仅做分词、标点停顿与发音处理；
- **G2P 与多音字**：中文转拼音，支持金融术语与多音字自定义词典（行/还/重/费率/尾号等）；词典支持热更新；
- **韵律与停顿**：依据逗号/句号与预测模型给出停顿、重音、语调；支持句内分块，让流式合成可以按短句/意群增量生成；
- **符号与字母数字**：如出现订单号、字母数字组合，需有统一读法规则（逐位/分组），并与 DialogMind 的 `speech.py` 约定一致；
- **可选 SSML**：为后续语速/停顿/重音控制保留扩展，但默认输入仍是纯口语化文本。

### 4.2 声学模型

候选路线：

| 路线 | 特点 | 适用 |
|---|---|---|
| 非自回归（FastSpeech2 / VITS 类） | 速度快、训练稳定，易做流式分块；自然度略逊于生成式 | 首期 MVP，低延迟 |
| Flow-Matching / 扩散类（如 CosyVoice 2 风格） | 自然度高、音色表现好，可流式分块 | 质量优先，需 GPU |
| 自回归 / LLM-based TTS | 韵律与表现力强，但首包与实现复杂度高 | 后期演进或特定音色 |

建议：
- 先做**轻量流式非自回归基线**满足延迟与稳定性，再评估升级到 flow-matching 模型提升自然度；
- 以**短句/意群为单位分块**合成，句首首包优先返回；同一 turn 内后续 segment 可并行/流水线预取；
- 支持多音色（speaker/voice ID）、语速/音量参数；模型训练支持中文普通话，数据域覆盖电话客服场景。

### 4.3 声码器

- HiFi-GAN / iSTFTNet 等轻量声码器，支持 chunk 级流式生成与 overlap-add；
- 输出采样率与电话网关对齐（8k/16k）；直接 8k 模型可减少后处理降采样损失，或 16k 合成后高质量重采样到 8k；
- 编码输出：PCM16 为主，按需支持 Opus/G.711（A-law/μ-law）。

### 4.4 训练数据与评测

- 数据：普通话客服语音语料（女性/男性客服音色）、领域金融文本（金额、费率、卡号尾号、日期、订单号、业务术语）；数据需授权脱敏合规；
- 训练：文本前端/声学模型/声码器可分开训练；支持多说话人；
- 评测集：金融域发音测试集（与 `speech.py` 规则对齐）、自然度盲测集、延迟/并发压测集；
- 评价指标：MOS/CMOS（人工盲测）、发音准确率、金额/尾号/日期专项正确率、TTFB/RTF、失败率；可选 TTS→ASR 回环 WER 自动检查（用 ASR 服务反听识别结果与原文比对）。

---

## 5. 服务接口设计

### 5.1 流式 WebSocket 协议（建议）

**连接**：`wss://<host>/v1/tts/stream`，握手带 `session_id`/鉴权 token。

**客户端 → 服务端**：

1. 首帧配置 JSON：
   ```json
   {
     "session_id": "s_abc",
     "turn_id": "tts_turn_1",
     "sample_rate": 8000,
     "encoding": "pcm_s16le",
     "voice": "female_service_01",
     "speed": 1.0,
     "volume": 1.0,
     "enable_tn": false
   }
   ```
2. 逐段文本帧：
   ```json
   {
     "type": "segment",
     "segment_index": 0,
     "text": "尾号五六七八这张卡，",
     "atomic": false
   }
   ```
3. 结束/取消：
   - `{"type": "finish"}`：flushes 当前 turn；
   - `{"type": "cancel"}`：立即中止当前 turn 后续合成（打断）；
   - `{"type": "close"}` / 断开连接：清理资源。

**服务端 → 客户端**：

- 音频分片（推荐二进制帧 + 前置 JSON 元数据；MVP 可 JSON base64 简化）：

  JSON 元数据示例：
  ```json
  {
    "type": "audio",
    "turn_id": "tts_turn_1",
    "segment_index": 0,
    "seq": 3,
    "is_final": false,
    "atomic": false,
    "sample_rate": 8000,
    "encoding": "pcm_s16le",
    "audio_bytes": 1600
  }
  ```
  随后二进制帧为该分片的 PCM16 音频（`audio_bytes` 字节）。最后一块 `is_final = true`。

- 控制帧：
  - `{"type": "ready", "session_id": ...}`
  - `{"type": "done", "turn_id": ...}`（finish 后全部合成完成）
  - `{"type": "cancelled", "turn_id": ...}`（取消确认）
  - `{"type": "error", "code": "...", "message": "..."}`

**关键约束**：

- 服务端按 `segment_index` 顺序返回音频；同一 segment 内分片顺序递增；
- 服务端不判断 `atomic` 是否可打断，只透传该标记；播放是否打断由 DialogMind 侧 `PlaybackController` 依据 `atomic` 决定；
- 收到 `cancel` 后，服务端应在 ≤100ms 内停止当前 turn 的后续音频输出并释放推理资源。

### 5.2 HTTP 批量接口（备选/评测）

- `POST /v1/tts/synthesize`：请求 JSON 含 `text`、`voice`、`sample_rate`、`encoding`、`speed`；
- 返回音频 bytes（或 base64 JSON）+ 时长/采样率信息；
- 用于离线评测、缓存预合成、非实时场景。

### 5.3 与 DialogMind 对接

实现 `TTSStream` 的远程适配器（建议 `dialog_brain/tts_remote.py` 或 `tts_service/src/.../dialog_adapter.py`）：

- `start(turn_id, sample_rate, voice)` → 建立 WS 连接、发送配置、等待 `ready`
- `synthesize_segment(segment_index, text, atomic)` → 发送 `segment`，读取音频分片直到该 segment 最后一块，构造 `TTSChunk(audio, is_final, segment_index, turn_id, text, atomic, sample_rate, provider)`
- `finish()` → 发送 `finish`，收集剩余分片/`done`
- `cancel()` → 发送 `cancel`，停止后续读取
- `close()` → 关闭连接

现有 `synthesize_generation(result, stream, turn_id, ...)` 可直接驱动，无需改生成层。

---

## 6. 播放控制与打断（与 DialogMind / ASR 协同）

1. **atomic 约束**：`GenerationResult` 的 `atomic=True` 分句（金额、日期、尾号、额度）必须整句播完；仅允许在 `atomic=False` 分句之间响应用户打断；
2. **打断流程**：ASR/VAD 检测到用户插话 → 播放控制器若位于可打断边界则调用 `TTSStream.cancel()` 并丢弃本 turn 剩余分句；若位于 atomic 句内则等待该句播完后再停止；
3. **取消与状态**：取消后旧 turn 的迟到工具结果由状态层乐观锁丢弃；新 turn 使用新的 `turn_id`，避免旧音频混入；
4. **回声协同**：TTS 播放期间需要 AEC 回声消除（或半双工静默门控 / 播放参考信号），避免 ASR 把播报识别为用户输入；
5. **失败处理**：TTS 断流/失败不能截断 atomic 句——重试或走备用引擎/完整重合成；失败时记录审计。

---

## 7. 部署与运维

### 7.1 部署形态

- Kubernetes 私有化部署：接入网关（CPU）+ 推理服务（GPU，模型常驻显存）；
- 同会话/同 turn 音频分片保持顺序；模型预热池减少冷启动；
- 模型版本管理：版本化镜像/目录，支持灰度与回滚；
- 连接池与并发：按峰值并发流数规划 GPU 数，压测单卡并发流数与 RTF 曲线。

### 7.2 可观测性

- 指标：活跃会话/turn 数、TTFB p50/p95/p99、整句合成延迟、RTF、音频时长、取消响应延迟、失败率、超时率、GPU 利用率、显存；
- 日志：记录 `session_id`、`turn_id`、`segment_index`、文本长度（可选脱敏）、耗时、状态；默认不落完整合成音频（除非审计需要并加密）；
- 告警：TTFB 超标、失败率上升、GPU 不可用、并发接近上限、cancel 响应超时。

### 7.3 安全与合规

- TLS / 服务间 mTLS；鉴权 token；
- 音频与文本不出内网；日志脱敏、权限最小化；
- 合成语音告知义务与留存策略符合金融合规；声音克隆需授权；
- 文本与音频、`turn_id`、`segment_index` 可追溯，便于和 DialogMind `fact_bindings` 审计对齐。

---

## 8. 评测方案

### 8.1 数据集与工具

- 发音专项集：金额（1150.00 元、0.05% 费率）、尾号、日期、订单号、业务术语；
- 自然度盲测集：覆盖 answer / clarify / escalate / retry_notice 四类话术；
- 延迟压测：不同文本长度、并发流数、8k/16k 输出；
- 回环评测（可选）：用 `asr_service` 识别 TTS 输出，与原文比对（尤其金额/日期/尾号关键实体）。

### 8.2 指标

| 类别 | 指标 |
|---|---|
| 准确性 | 发音专项准确率、关键实体（金额/尾号/日期）读音正确率、回环 WER |
| 自然度 | 人工 MOS/CMOS、停连自然度、机械感问题率 |
| 延迟 | TTFB、单句合成延迟、RTF（p50/p95/p99） |
| 稳定性 | 并发流数、失败率、超时率、取消响应延迟 |
| 端到端 | 接入 DialogMind 后首响、打断成功率、任务完成率 |

### 8.3 验收方式

- 离线：发音集 + 自然度盲测 + 回环评测；
- 在线仿真：回放音频流与并发压测，验证 8k/16k 输出、取消/断连/超时；
- 灰度：小流量对比自研 TTS 与厂商/基线，观察自然度反馈、延迟与失败率。

---

## 9. 里程碑规划

| 阶段 | 内容 | 产出 |
|---|---|---|
| 0（已完成） | DialogMind 侧 TTS 契约 + MockTTS + 链路 | `dialog_brain/tts.py`、`tts_demo.py`、`tests/test_tts.py`（10 个测试） |
| 1（文本前端/骨架已完成） | 离线 TTS 基线 + 文本前端/评测集 | 已实现 `TextFrontend`（禁二次 TN、分句停顿、发音词典）+ `MockTTSBackend`；真实模型与评测集待做 |
| 2（MVP 已完成） | 流式服务 MVP（WebSocket + 分片音频 + cancel + 8k/16k） | 已实现 `tts_service/src/tts_service/`：引擎、WS/HTTP 服务、`RemoteTTSStream`/`InProcessTTSStream`、20 个测试、`scripts/e2e_demo.py` |
| 3（真实后端已接入） | 领域优化（金融词典、多音字、韵律、自然度） | 已接入 sherpa-onnx VITS（`backends/sherpa.py`、`configs/sherpa_onnx.json`、`scripts/sherpa_smoke.py`）与 CosyVoice 2（`backends/cosyvoice.py`、`configs/cosyvoice2.json`、`scripts/cosyvoice_smoke.py`）真实 TTS 后端；模型许可/领域微调/自然度评测待做 |
| 4 | PlaybackController：atomic 打断 + 与 ASR/AEC 协同 + 固定话术缓存 | 端到端语音交互演示 |
| 5 | 压测、灰度、监控告警、fallback 与回滚 | 上线运行方案 |

---

## 10. 风险与应对

| 风险 | 影响 | 应对 |
|---|---|---|
| 首包延迟超标 | 端到端首响变慢 | 流式分块合成、短句优先、预热连接、轻量模型/声码器、GPU 加速 |
| 二次文本归一化读错金额 | 事实播报错误 | 文本前端禁用 TN、与 `speech.py` 规则对齐、发音回归测试 |
| 多音字/金融术语读错 | 可听性/专业性差 | 自定义发音词典、多音字标注、专项测试集 |
| 自然度不足 | 体验差 | 升级声学模型/声码器、领域数据微调、盲测迭代 |
| 打断不生效/截断 atomic 句 | 金额播报不完整 | 服务端 cancel 通路 + 播放控制器 boundary 检查 + 超时回滚 |
| 自播回声被 ASR 识别 | 误打断/误触发 | AEC 回声消除 / 半双工门控 / 播放参考信号 |
| GPU 并发不足 | 合成排队、延迟抖动 | 容量规划、限流、弹性扩容、保留厂商 TTS fallback |
| 合规风险 | 不可上线 | 私有化、授权音色、合成告知、日志脱敏与审计 |

---

## 11. 目录规划（`tts_service/`）

```
tts_service/
  docs/technical_design.md   # 本方案
  README.md                  # 模块说明
  src/                       # 待实现：文本前端、声学模型、声码器、服务、适配器
  configs/                   # 待实现：模型配置、发音词典、音色配置、部署配置
  tests/                     # 待实现：单测、集成测试、发音/延迟评测
  scripts/                   # 待实现：导出/量化/压测/评测脚本
```
