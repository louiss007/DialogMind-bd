# SemanticFrame 语义帧字段说明

`SemanticFrame` 定义在 `dialog_brain/contracts.py`，是理解层（Layer ①）唯一的输出契约，也是状态层（Layer ②）和决策层（Layer ③）的输入。它只包含结构化数据，不包含任何自然语言句子。

## 顶层字段

| 字段 | 类型 | 含义 | 下游谁用 |
|---|---|---|---|
| `turn_id` | `str` | 本轮对话的唯一 ID，用于把 frame、状态事件、工具结果串成可回放/可审计的一条链 | 状态层、日志追踪 |
| `intent` | `Intent` | 用户这一轮想做的事情（见下） | 状态层决定建/挂起任务，决策层决定路由 |
| `slots` | `list[Slot]` | 从本轮话里抽出的槽位（见下） | 状态层写入任务槽位，决策层补参数/判断缺失 |
| `subject` | `Subject \| None` | **本轮操作的主体**（通常是某张卡），独立维度，不埋在槽位里 | 状态层主体切换判断、不变量校验；生成层主体一致性断言 |
| `references` | `list[Reference]` | 指代消解结果（"那张卡""那笔"指向哪个主体），记录来源 | 审计/调试"它为什么用了这张卡" |
| `sentiment` | `dict` | 情绪信号 `{"label": "negative"/"neutral", "intensity": 0~1}`，用于话术安抚/优先级 | 决策、生成（话术语气） |
| `ambiguity` | `list[dict]` | **显式声明"哪里没听懂"**，如缺槽、低置信、指代未解析、槽位幻觉被丢弃 | 决策层据此澄清/转人工；评测层算歧义识别召回 |
| `asr` | `dict` | ASR 元信息：`confidence`（语音识别置信度）和 `repaired`（修复记录，如 `["帳單→账单"]`） | 低 ASR 置信度可促成澄清；审计/纠错评测 |
| `raw_text` | `str` | ASR 修复后的文本，**所有 `span` 都以它为坐标系** | 槽位回切校验、生成/调试溯源 |

## 嵌套结构

### Intent

- `name`：意图名（`query_bill`、`apply_refund`、`resume_task`、`unknown` 等）
- `confidence`：置信度（已按意图校准过阈值，不是直接采信模型 softmax）
- `source`：来源层级 `rule` / `small_model` / `llm`，方便定位是哪一级判的

### Slot

- `name`：槽位名（`card_no` / `bill_type` / `order_no` / `amount`）
- `raw`：用户原话片段（如 `"五六七八"`）
- `normalized`：归一化后的值（如 `"5678"`、`"current"`、金额 `"30000"` 分）
- `span`：`raw` 在 `raw_text` 中的字符区间 `[start, end]`。**硬校验**：`raw_text[start:end] == raw`，不成立就丢弃槽位（防槽位幻觉）
- `source`：该槽位由 `rule` / `small_model` / `llm` 哪一级抽出
- `confidence`：槽位置信度

### Subject

- `type`：主体类型（目前是 `card`）
- `id`：主体标识（如 `CARD_5678`）
- `evidence`：主体证据来源，三选一：
  - `explicit`：用户明确说了（"尾号五六七八"）
  - `state`：从状态/指代继承来的（"那张卡"或沿用当前主体）
  - `inferred`：推断出来的（当前实现保留给扩展）
  - 作用：决策层据此决定要不要先确认主体，也用于审计"这个主体是不是用户亲口说的"

### Reference

- `token`：指代词（`"那张卡"`、`"那张"`、`"那笔"` 等）
- `resolved_to`：解析到的主体/对象 ID
- `source`：解析依据，如 `state.active_task` 或 `state.task_t1`（来自哪个任务上下文）

### ambiguity 元素

目前代码中出现的 `type`：

- `{"type": "missing_slot", "slot": "bill_type"}`：意图必需但尚未提供的槽位
- `{"type": "low_confidence", "intent": ..., "confidence": ...}`：置信度低于该意图校准阈值
- `{"type": "unresolved_reference", "token": ...}`：指代词在状态里找不到可解析对象
- `{"type": "dropped_hallucinated_slot", "slot": ...}`：LLM 给的槽位 `span` 回切失败，已丢弃
- `{"type": "llm_output_invalid"}`：LLM 输出结构不合法

## 四个最关键的字段

1. `intent.confidence` → 下游判断是否走快路径 / 是否该澄清
2. `slot.span` → 出问题能追到原话，也是防幻觉的代码校验依据
3. `subject.evidence` → 主体是用户亲口说的还是从状态继承的
4. `ambiguity` → 理解层明确承认自己哪里没懂，而不是硬猜

## 示例（demo 第二轮）

用户："哦对了，尾号五六七八那张卡要还多少？"

```json
{
  "turn_id": "turn2",
  "intent": {"name": "query_bill", "confidence": 0.94, "source": "rule"},
  "slots": [
    {
      "name": "card_no",
      "raw": "五六七八",
      "normalized": "5678",
      "span": [6, 10],
      "source": "rule",
      "confidence": 0.99
    }
  ],
  "subject": {"type": "card", "id": "CARD_5678", "evidence": "explicit"},
  "references": [],
  "sentiment": {"label": "neutral", "intensity": 0.0},
  "ambiguity": [{"type": "missing_slot", "slot": "bill_type"}],
  "asr": {"confidence": 0.91, "repaired": []},
  "raw_text": "哦对了，尾号五六七八那张卡要还多少？"
}
```

注意 `ambiguity` 里明确说缺 `bill_type`（理解层没有猜），随后决策层才根据策略把 `bill_type` 推断为 `current`，并把推断结果写进 `Action.inferred` 留痕——理解层和决策层的职责由此分开。
