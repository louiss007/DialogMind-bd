# DialogueState 字段说明

`DialogueState` 定义在 `dialog_brain/contracts.py`（状态层 Layer ② 的**唯一事实来源**）。所有状态变更都由 `dialog_brain/state_layer.py` 通过事件（`_apply_event` + `_commit`）完成，每次提交后校验不变量（`check_invariants`）。

## 一、顶层字段

```python
@dataclass
class DialogueState:
    session_id: str
    auth: AuthInfo = field(default_factory=AuthInfo)
    subject_context: SubjectContext = field(default_factory=SubjectContext)
    tasks: list[Task] = field(default_factory=list)
    pending_confirm: list[str] = field(default_factory=list)
    version: int = 0
    event_log: list[dict[str, Any]] = field(default_factory=list, repr=False, compare=False)
```

| 字段 | 类型 | 作用 |
|---|---|---|
| `session_id` | `str` | 会话/通话唯一 ID。用于关联 ASR 流（`consume_asr_stream` 会把它传给 `stream.start(session_id)`）、事件日志、trace 与审计；`replay(session_id, events, auth)` 重建状态时需要它。 |
| `auth` | `AuthInfo` | 当前会话的身份鉴权状态（见下）。 |
| `subject_context` | `SubjectContext` | 当前操作主体（哪张卡）及历史主体集合（见下）。 |
| `tasks` | `list[Task]` | **任务栈**（按创建顺序保存全部任务，包括 active/suspended/closed）。不是“只有一个当前任务对象”，从而支持挂起/恢复、避免串话。`active_task()` 返回第一个 `status=="active"` 的任务，`task(task_id)` 按 ID 查找。 |
| `pending_confirm` | `list[str]` | 待用户确认的事项列表（例如 `"subject_switch"`）。目前是**预留扩展字段**：契约、`state_summary()`、`to_dict()` 中有它，但当前编排流程没有写入逻辑，后续做“切换主体需确认/危险操作二次确认”时使用。 |
| `version` | `int` | 状态版本号，每次 `_commit()` 有事件提交时 +1。用途：<br>① 乐观锁——异步工具结果携带派发时的 `dispatched_version`，`apply_tool_result()` 中若 `dispatched_version != state.version` 则判为陈旧并丢弃（`stale_tool_result_dropped`）；<br>② trace/审计；<br>③ `replay()` 按事件里的 version 还原。 |
| `event_log` | `list[dict]` | 事件溯源日志：每个已应用事件（`task_pushed`、`task_suspended`、`slots_updated`、`tool_result_recorded`、`clarify_requested`、`task_failed`、`auth_updated` 等）带上 `seq`、`version` 后深拷贝追加；**不包含在 `to_dict()` 快照中**（`repr=False, compare=False`），用于 `replay()` 确定性重建与审计回放。 |

## 二、嵌套字段详解

### 1. `auth: AuthInfo`

```python
@dataclass
class AuthInfo:
    level: str = "L0"          # L0 / L1 / L2
    verified_at: Optional[str] = None
    expires_at: Optional[str] = None
```

| 字段 | 作用 |
|---|---|
| `level` | 鉴权等级，等级序为 `AUTH_RANK = {"L0":0,"L1":1,"L2":2}`。每个意图有 `REQUIRED_AUTH`（如 `query_bill: L1`、`apply_refund/report_loss: L2`）。**状态层建任务门禁**：`apply()` 发现鉴权不足则**不创建任务**，返回 `effects=[{"type":"auth_required"}]`；不变量校验 active 任务鉴权满足要求；决策层也会据此返回 `escalate(reason="auth_failed")`。通过 `state_layer.set_auth()` 更新（降级若导致 active 任务鉴权不足会触发不变量异常）。 |
| `verified_at` | 身份验证完成时间，写入 `auth_updated` 事件留痕/审计；当前逻辑未用它做过期判断。 |
| `expires_at` | 鉴权过期时间（可选）。目前仅存储与快照序列化，**尚未实现过期校验**，是后续扩展点。 |

### 2. `subject_context: SubjectContext`

```python
@dataclass
class SubjectContext:
    active: Optional[str] = None   # 如 "CARD_5678"
    seen: list[str] = field(default_factory=list)
```

| 字段 | 作用 |
|---|---|
| `active` | 当前活跃主体（通常为卡号 ID）。在 `task_pushed`/`task_resumed` 时更新为对应任务 subject；任务关闭且无 active 任务时可能为 `None`。用途：<br>• 不变量要求 `active in [未关闭任务的 subject]`；<br>• `state_summary()` 传给理解层，用于指代消解（“那张卡”）；<br>• 生成层主体一致性断言、切卡判断等。 |
| `seen` | 本会话出现过的所有主体（按首次出现顺序去重）。任务 push/resume 时追加。用途：`state_summary()` 提供给理解层判断指代/历史主体、审计与“是否见过该卡”的参考；目前不会自动清理。 |

### 3. `tasks: list[Task]`

```python
@dataclass
class Task:
    task_id: str
    type: str
    subject: Optional[str]
    status: str = "active"        # active | suspended | closed
    slots: dict[str, Slot] = field(default_factory=dict)
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    resume_point: Optional[str] = None
    retry_count: int = 0
```

| 字段 | 作用 |
|---|---|
| `task_id` | 任务唯一标识，如 `t1`、`t2`（`_next_task_id` 递增生成）。被工具结果乐观锁 `ToolResult(task_id, ...)`、事实引用 `t2.result.bill_amount`、挂起/恢复事件、审计引用。 |
| `type` | 任务意图类型（`query_bill` / `query_limit` / `report_loss` / `query_refund_progress` / `apply_refund`）。决定必填槽位、所需鉴权、调用的工具、回答模板、快路径白名单判断等。 |
| `subject` | 该任务绑定的主体（`CARD_xxxx`）。**主体是一等字段**而非埋在槽位里：所有工具参数、事实池尾号、生成断言都带它。不变量要求所有未关闭任务必须有 subject。 |
| `status` | 任务状态：`active`（当前进行中，≤1 个）、`suspended`（被切换挂起，未关闭，可恢复）、`closed`（已关闭，事件支持但当前编排流程尚未自动 close 已完成任务，以便复用缓存结果）。切换主体/意图时执行 **suspend + push 新任务**，不会覆盖旧任务。 |
| `slots` | 挂在任务下的槽位字典：`name -> Slot`（含 `raw/normalized/span/source/confidence`）。槽位是任务的属性，避免跨任务污染。**槽位值变化时**（事件 `slots_updated`）自动清空该任务 `tool_results`（旧参数缓存作废），并清除对应 `clarify:<slot>` 的 `resume_point`。 |
| `tool_results` | 该任务的工具结果列表，每条形如 `{"result_id": "r1", "tool": "query_bill", "data": {...}}`，按时间顺序追加。决策层 `_try_answer` / 生成层 `resolve_fact` 从最新结果解析 `fact_refs`（`<task_id>.result.<field>`）；写回前经乐观锁校验；槽位变化会清空。 |
| `resume_point` | 任务被中断/挂起时的恢复点：<br>• `"await_reply"`：因切换主体/意图被挂起；<br>• `"clarify:<slot>"`：正在等待用户补充某槽位（`record_clarify` 写入）；<br>• 恢复任务（`task_resumed`）或对应槽位补齐时清空为 `None`。<br>用于 `resume_task` 流程、trace 展示与后续恢复策略。 |
| `retry_count` | 工具失败计数：`record_tool_failure` 时 +1；决策层 `retry_count >= MAX_TOOL_RETRIES(2)` 时升级 `escalate(repeated_tool_failure)`。注意：目前只在失败时累加，成功时未重置（可在后续按需调整）。 |

## 三、四条不变量（每次提交后校验）

`check_invariants(state)` 检查，违反抛 `InvariantViolation`：

1. `multiple_active_tasks`：最多 1 个 `status=="active"` 的任务；
2. `task_without_subject`：所有未关闭任务必须有 `subject`；
3. `active_subject_not_in_live_tasks`：`subject_context.active`（非 None 时）必须属于未关闭任务的主体集合；
4. `insufficient_auth_for:<type>`：每个 active 任务的鉴权等级满足 `REQUIRED_AUTH[task.type]`。

## 四、字段与事件的对应关系

| 事件 | 影响的字段/行为 |
|---|---|
| `task_pushed` | `tasks` 追加任务；`subject_context.active` 更新；`subject` 加入 `seen` |
| `task_suspended` | 任务 `status=suspended`、`resume_point` 设置（如 `await_reply`） |
| `task_resumed` | 任务 `status=active`、`resume_point=None`；`subject_context.active` 切换回来 |
| `task_closed` | 任务 `status=closed`；若 active 变为空则更新 `subject_context.active` |
| `slots_updated` | `task.slots[name]` 更新；值变化时清空 `tool_results`；清除匹配的 `clarify:<slot>` resume_point |
| `clarify_requested` | `resume_point = "clarify:<slot>"` |
| `tool_result_recorded` | `tool_results` 追加 `{result_id, tool, data}` |
| `task_failed` | `retry_count += 1` |
| `auth_updated` | 更新 `auth.level/verified_at/expires_at` |

每次提交 `_commit()`：`version += 1`，事件打上 `seq`/`version` 后写入 `event_log`。

## 五、示例（两轮 demo 后的状态）

```json
{
  "session_id": "s_demo",
  "auth": {"level": "L1", "verified_at": "2026-01-01T00:00:00", "expires_at": null},
  "subject_context": {
    "active": "CARD_5678",
    "seen": ["CARD_1234", "CARD_5678"]
  },
  "tasks": [
    {
      "task_id": "t1",
      "type": "query_bill",
      "subject": "CARD_1234",
      "status": "suspended",
      "slots": {
        "card_no": {"name": "card_no", "raw": "一二三四", "normalized": "1234", "span": [5, 9], "source": "rule", "confidence": 0.99},
        "bill_type": {"name": "bill_type", "raw": "本期", "normalized": "current", "span": [12, 14], "source": "rule", "confidence": 0.98}
      },
      "tool_results": [
        {"result_id": "r1", "tool": "query_bill", "data": {"bill_amount": 880000, "due_date": "2025-12-10"}}
      ],
      "resume_point": "await_reply",
      "retry_count": 0
    },
    {
      "task_id": "t2",
      "type": "query_bill",
      "subject": "CARD_5678",
      "status": "active",
      "slots": {
        "card_no": {"name": "card_no", "raw": "五六七八", "normalized": "5678", "span": [6, 10], "source": "rule", "confidence": 0.99}
      },
      "tool_results": [
        {"result_id": "r1", "tool": "query_bill", "data": {"bill_amount": 115000, "due_date": "2025-12-25"}}
      ],
      "resume_point": null,
      "retry_count": 0
    }
  ],
  "pending_confirm": [],
  "version": 4
}
```

（`event_log` 不参与 `to_dict()` 快照输出，但保存在内存状态中，可用于 `replay()` 重建与审计。）

## 六、设计要点

- **纯函数**：`apply(state, frame)` 深拷贝后生成事件、提交、校验，返回 `(new_state, effects)`，不修改入参；状态只能由程序写，没有任何模型直接写字段。
- **事件溯源**：所有变更经 `_apply_event`，`replay(session_id, events, auth)` 可确定性重建；`event_log` 中记录 `seq/version`，回放时 `version` 取自事件。
- **乐观锁**：异步工具结果必须带 `task_id` 与 `dispatched_version`，与当前 `version` 不一致即丢弃，防止打断后迟到结果污染新任务。
- **预留未启用**：`pending_confirm`（确认流程）、`auth.expires_at`（过期校验）、`task_closed` 自动关闭、`retry_count` 成功重置，均为后续扩展点。
