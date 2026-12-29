# GenerationResult 字段说明

`GenerationResult` 定义在 `dialog_brain/contracts.py`，是生成层（Layer ④）的输出契约，也是 TTS 层的输入契约。它只包含**已通过断言的口语化文本分句**和**事实绑定**，不含原始数字或业务字段。

## 一、顶层字段

```python
@dataclass
class GenerationResult:
    segments: list[OutputSegment]
    fact_bindings: dict[str, str] = field(default_factory=dict)
```

| 字段 | 类型 | 作用 |
|---|---|---|
| `segments` | `list[OutputSegment]` | 按播报顺序排列的分句列表。每句带 `text`（口语化文本）与 `atomic`（是否不可打断）。TTS 按此列表逐段合成、逐段播放。 |
| `fact_bindings` | `dict[str, str]` | 事实绑定映射：`口语化文本片段 -> fact_ref`。例如 `"一千一百五十元整": "t2.result.bill_amount"`，用于把播报里的数字/日期/尾号追溯回状态层中具体任务工具结果字段，是事实一致性与审计的物理基础。 |

### 辅助属性 / 方法

| 成员 | 作用 |
|---|---|
| `text`（property） | 把所有 `segments[].text` 直接拼接成整段播报文本（用于断言、日志、ASR 回听、TTS 整句接口等）。 |
| `trace_text`（property） | 用 `/` 连接各分句，展示分句边界，如 `尾号五六七八这张卡，/本期应还一千一百五十元整，/最后还款日是十二月二十五号。`，主要用于 trace/demo 可读输出。 |
| `to_dict()` | 序列化为 `{"segments": [{"text":..., "atomic":...}], "fact_bindings": {...}}`，写入 `TurnResult` trace、评测与日志。 |

## 二、`OutputSegment` 字段

```python
@dataclass
class OutputSegment:
    text: str
    atomic: bool = False
```

| 字段 | 类型 | 作用 |
|---|---|---|
| `text` | `str` | 该分句的口语化播报文本。来源：模板渲染（`TEMPLATES` 中每个 segment 的模板字符串经 `fact_pool` 口语化字段填入）或 LLM 兜底生成（只看到口语化 `fact_pool`）。文本中**不出现原始数字**（金额是“一千一百五十元整”、日期是“十二月二十五号”、尾号是“五六七八”），标点（逗号/句号）保留用于 TTS 韵律。 |
| `atomic` | `bool` | 该分句是否**不可打断**。`True` 表示必须整句播完（典型是含金额、日期、尾号、额度等关键事实的句子，避免 TTS 被打断后播报出“一千二”与“一万二”这类截断歧义）；`False` 表示可在该分句边界响应用户插话（barge-in）。该标记由模板静态定义（或 LLM 兜底时若分句含事实值则强制置 `True`），并透传到 `TTSChunk.atomic`，由未来 `PlaybackController` 执行打断策略。 |

## 三、`fact_bindings` 详细说明

- **Key**：输出文本中实际出现的口语化事实值（如 `"一千一百五十元整"`、`"十二月二十五号"`）。断言要求每个 key 必须在输出文本中真实出现，否则报 `binding_not_in_output`。
- **Value**：事实引用 `fact_ref`，格式 `<task_id>.result.<field>`（如 `"t2.result.bill_amount"`），对应状态层某任务 `tool_results` 里的字段；`state_layer.resolve_fact(state, ref)` 可按此找到最新结果中的原始值（例如 115000 分）。
- **生成方式**：
  - 模板路径：`_render_template()` 检查模板段占位符是否使用了 `fact_refs` 映射的字段（如 `{bill_amount_spoken}`），把渲染值登记为 binding；若同一口语值对应不同 `fact_ref` 会抛 `ambiguous_fact_binding`；
  - LLM 兜底路径：`_generate_with_llm()` 扫描 LLM 输出分句是否包含 `fact_pool` 里的口语化事实值，命中后自动登记绑定并强制该段 `atomic=True`。
- **可为空**：澄清（`render_clarify`）、转人工（`render_escalate`）、工具错误提示（`render_tool_error`）以及主体派生模板（如 `loss_reported` 只播报卡号尾号，尾号来自 task subject 而非工具字段）的 `fact_bindings` 为 `{}`。
- **作用**：
  1. **事实一致性断言**：`assert_output()` 检查输出中每个数字 token（阿拉伯数字/中文数词）必须能在 fact_pool 口语值中找到，且所有 binding 的 key 真实出现在输出中；
  2. **审计/可追溯**：最终播报的每个金额/日期都能反查回 `t2.result.bill_amount` 等事实来源；
  3. **评测**：`evaluation.py` 的 `fact_binding_accuracy` 与 `binding_traceability` 直接对比 gold bindings；
  4. **TTS/ASR 回环验证**：便于将播报文本与原始事实逐字段核对。

## 四、示例

### 1. 正常回答（账单查询，第二轮 demo）

```json
{
  "segments": [
    {"text": "尾号五六七八这张卡，", "atomic": false},
    {"text": "本期应还一千一百五十元整，", "atomic": true},
    {"text": "最后还款日是十二月二十五号。", "atomic": false}
  ],
  "fact_bindings": {
    "一千一百五十元整": "t2.result.bill_amount",
    "十二月二十五号": "t2.result.due_date"
  }
}
```

- `segments[0]` 的尾号来自任务 `subject`（`CARD_5678` → `尾号五六七八`），所以不进入 `fact_bindings`；
- `segments[1]` 金额句 `atomic=true`，其口语值绑定到 `t2.result.bill_amount`；
- `segments[2]` 日期句含事实但模板标了 `atomic=false`（实际生产中可按需调整为不可打断；当前由模板决定）。

### 2. 澄清 / 转人工 / 工具错误

```json
{
  "segments": [{"text": "请问您要查本期账单还是上期账单？", "atomic": true}],
  "fact_bindings": {}
}
```

非回答类输出一般整段作为一个 `atomic=true` 分句，无事实绑定。

## 五、使用方与关键约束

| 使用方 | 用到的字段 |
|---|---|
| 编排层 `Orchestrator` | `TurnResult.output`；trace 中记录 `output.to_dict()`；fail-closed 时用生成层安全的转人工结果替代 |
| TTS 契约 `dialog_brain/tts.py` | `synthesize_generation(result, stream, ...)` 按 `segments` 顺序逐段调用 `synthesize_segment(index, seg.text, atomic=seg.atomic)`；`TTSChunk` 透传 `segment_index`/`text`/`atomic`，`atomic` 决定能否 barge-in |
| 评测 `evaluation.py` | `output_contains_accuracy`、`fact_binding_accuracy`、`atomic_flag_accuracy`、`banned_word_violations`、`subject_mismatch_violations`、`length_compliance`、`binding_traceability` |
| 审计/日志 | `to_dict()`、`text`、`trace_text`、`fact_bindings` |

关键设计点：

- **生成层只负责“怎么说”**：事实由决策层 `Action.fact_refs` 指定，生成层通过 `resolve_fact` 解析后口语化注入；模型/模板碰不到原始数值，避免算错/四舍五入；
- **输出必须过断言**：`assert_output()` 对 `segments` 拼接文本做事实/主体/合规词/长度/绑定校验，失败抛 `GenerationAssertionError`，编排层 fail-closed 转人工；
- **分句即播放单元**：`segments` 的切分与 `atomic` 标记直接决定 TTS 分片与打断边界；
- **绑定可追溯**：`fact_bindings` 把自然语言播报与状态层工具结果字段一一对应，是金融场景审计链的最后一环。
