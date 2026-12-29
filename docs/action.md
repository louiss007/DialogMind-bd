# Action 字段说明

`Action` 定义在 `dialog_brain/contracts.py`，是决策层（Layer ③）的输出契约：**只描述“下一步做什么”，不包含任何自然语言话术**。`to_dict()` 会按 `action` 类型选择性输出字段（见下）。

## 一、字段总表

| 字段 | 类型 | 默认 | 作用 |
|---|---|---|---|
| `action` | `str` | 必填 | 动作类型（判别字段）：`call_tool` / `clarify` / `answer` / `escalate`；另编排层在工具失败时会生成 `retry_notice`。 |
| `tool` | `Optional[str]` | `None` | `call_tool` 时要调用的工具名；`retry_notice` 时记录失败的工具名（用于日志/重试提示，不会再次调用）。 |
| `args` | `dict[str, Any]` | `{}` | `call_tool` 的工具参数，由 `_build_tool_args()` 从任务槽位 + 推断值构造（如 `{"card_no":"5678","bill_type":"current"}`）。 |
| `reason` | `str` | `""` | 机器可读的决策原因，写入 trace/审计，便于定位“为什么做了这个动作”。 |
| `risk` | `str` | `"none"` | 风险级别（`none` / `high` 等）。风险规则命中时 `escalate` 置为 `high`；正常动作默认 `none`。 |
| `fallback` | `Optional[str]` | `None` | 动作失败时的声明式兜底（`call_tool` 设 `"escalate:tool_error"`）。当前编排层是显式 `try/except ToolError` + `retry_count` 升级，`fallback` 作为契约/审计保留，供后续执行引擎统一调度。 |
| `deadline_ms` | `int` | `300` | `call_tool` 的超时预算（毫秒），符合工具延迟预算；当前同步 mock 工具不强制执行，写入 trace 供后续异步超时控制。 |
| `slot` | `Optional[str]` | `None` | `clarify` 时要追问的槽位名（如 `bill_type` / `subject` / `order_no` / `amount` / `intent`）。 |
| `candidates` | `list[str]` | `[]` | `clarify` 的候选选项（来自 `SLOT_CANDIDATES`，如 `bill_type` → `["本期","上期"]`）；无候选时为空列表。 |
| `fact_refs` | `list[str]` | `[]` | `answer` 引用的事实引用列表，格式 `<task_id>.result.<field>`（如 `t2.result.bill_amount`）；生成层据此从 `tool_results` 解析事实、组装 fact_pool 与 `fact_bindings`。 |
| `template` | `Optional[str]` | `None` | `answer` 使用的回答模板名（`bill_summary` / `limit_summary` / `refund_submitted` / `refund_progress` / `loss_reported`）；为 `None` 时生成层走 LLM 生成兜底。 |
| `handoff` | `Optional[str]` | `None` | `escalate` 的转接目标，目前固定 `"human"`（转人工）；预留给后续 `"auth"` / 队列等。 |
| `inferred` | `dict[str, Any]` | `{}` | `call_tool` 时记录通过策略推断补全的槽位值（如上下文缺 `bill_type` 推断为 `{"bill_type":"current"}`），让“推断出来的参数”可审计；当前不写回任务槽位。 |

## 二、按 `action` 类型看有效字段（与 `to_dict()` 输出一致）

### 1. `call_tool` — 调工具

字段：`action`、`tool`、`args`、`reason`、`risk`、`fallback`、`deadline_ms`、`inferred`

生成位置：决策层候选枚举 `_enumerate_candidates()` + 快/慢路径选择。

```json
{
  "action": "call_tool",
  "tool": "query_bill",
  "args": {"card_no": "5678", "bill_type": "current"},
  "reason": "slots_complete",
  "risk": "none",
  "fallback": "escalate:tool_error",
  "deadline_ms": 300,
  "inferred": {"bill_type": "current"}
}
```

`reason` 取值示例：

- `slots_complete`：快路径（白名单意图 + 置信度足够）直接调用；
- `slots_complete_slow_path`：慢路径无 LLM planner 时的确定性默认候选；
- `slow_path_llm`：慢路径由 `LLMPlanner` 从枚举候选中选中。

### 2. `clarify` — 向用户补充信息

字段：`action`、`slot`、`candidates`、`reason`

生成位置：`_clarify_action()`（缺失槽位时，按 `SLOT_INFO_GAIN` 信息增益排序选第一个）、无 active 任务且意图未知时 `unknown_intent`。

```json
{
  "action": "clarify",
  "slot": "bill_type",
  "candidates": ["本期", "上期"],
  "reason": "missing_slot"
}
```

`slot` 可能是 `subject` / `order_no` / `amount` / `bill_type` / `intent`；编排层会调用 `state_layer.record_clarify()` 把任务 `resume_point` 设为 `clarify:<slot>`，生成层用 `CLARIFY_TEMPLATES[slot]` 渲染澄清话术。

### 3. `answer` — 回答用户

字段：`action`、`fact_refs`、`template`、`reason`、`risk`（`to_dict()` 中会带 `reason`）

生成位置：`_try_answer()`（根据任务最近一次工具结果与 `ANSWER_TEMPLATES` 映射）。

```json
{
  "action": "answer",
  "fact_refs": ["t2.result.bill_amount", "t2.result.due_date"],
  "template": "bill_summary",
  "reason": "tool_result_ready",
  "risk": "none"
}
```

- 生成层 `resolve_fact()` 按 `fact_refs` 从 `tool_results` 取原始值，经口语化后渲染模板，并生成 `fact_bindings`；
- `report_loss` 模板无工具事实字段，`fact_refs` 可为空（卡片尾号来自任务 subject）；
- `answer` 也可以直接复用缓存结果（槽位未变时 `_try_answer` 命中，例如指代复述或恢复挂起任务）。

### 4. `escalate` — 转人工

字段：`action`、`reason`、`handoff`、`risk`

```json
{
  "action": "escalate",
  "reason": "auth_failed",
  "handoff": "human",
  "risk": "none"
}
```

常见 `reason`：

- 风险合规规则：`third_party_access` / `illegal_use` / `sensitive_credential_request`（此时 `risk="high"`）
- `auth_failed`：鉴权等级不足
- `repeated_tool_failure`：工具失败达到 `MAX_TOOL_RETRIES=2`
- `no_active_task` / `no_answer_template` / `user_requested_human`
- 编排/播放侧还可能产生：`stale_tool_result`、`generation_blocked`（生成断言失败 fail-closed）、`unknown_action`

生成层按 `reason` 选择 `ESCALATE_TEMPLATES` 话术（如 `auth_failed` → 身份验证转人工）。

### 5. `retry_notice` — 工具失败但未达升级阈值（编排层生成）

`orchestrator.py` 捕获 `ToolError` 后调用 `record_tool_failure()`，若 `retry_count < 2` 生成：

```json
{"action": "retry_notice", "reason": "tool_error", "tool": "query_bill"}
```

由生成层渲染 `TOOL_ERROR_SEGMENTS`（“系统暂时没查到，我再帮您确认，或者为您转人工。”）；再次失败达到 2 次则升级为 `escalate(repeated_tool_failure)`。

## 三、设计约束与使用方

| 使用方 | 用到的字段 |
|---|---|
| 编排层 `Orchestrator` | `action` 分支；`call_tool` → `tool`/`args`；`answer` → 生成；`clarify` → `slot` + 记录状态；`escalate` → `reason`/`handoff` |
| 状态层 | 由编排层根据 `clarify.slot` 写 `resume_point`；工具结果通过 `TaskResult` 写入任务 |
| 生成层 `GenerationLayer` | `answer` 的 `fact_refs`/`template`；`clarify` 的 `slot`；`escalate` 的 `reason` |
| 评测 `evaluation.py` | 从 trace 中读取决策 `detail`（`action`/`tool`/`args`/`inferred`）做工具参数/推断准确率等指标 |
| 审计 / trace | `to_dict()` 输出写入 trace；`reason`/`risk`/`inferred`/`deadline_ms`/`fallback` 提供可追溯性 |

关键点：

- **动作空间封闭**：候选由规则枚举，LLM planner 只能从枚举候选中选择（经 `_validate_planner_choice` 校验），不能自由创造动作/工具；
- **只输出动作不输出话术**：具体说法全部交给生成层模板/断言，保证事实与主体可控；
- **字段条件序列化**：`to_dict()` 仅按动作类型输出相关字段，避免无意义字段混入 trace/协议。
