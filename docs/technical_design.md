# DialogMind-bd 技术方案文档

> 金融语音客服「对话大脑」四层架构实现方案
> 对应代码分支：`dev_zhengfu_20261222`（commit `16e4453 接入真实LLM`，`dialog_brain/` 包，纯 Python 标准库）

---

## 1. 背景与目标

金融客服对话具有三个刚性特征：**任务有状态、事实必须正确、出错必须可追责**。端到端大模型方案延迟更低、代码更少，但无法回答“它为什么这么说”，也无法在写入时拦住串话、越权、事实漂移，因此不可上线。

本方案把一次对话拆成四层，每层有独立的结构化契约，可分别观测、评测、替换和做确定性校验：

| 层 | 职责 | 输入 | 输出 | 延迟预算（理想） | 是否用模型 |
|---|---|---|---|---|---|
| ① 理解层 | 把口语转成结构化语义帧 | ASR 文本 + 状态摘要 | `SemanticFrame` | 100–150ms | 规则 + 小模型 + LLM |
| ② 状态层 | 维护唯一事实来源 | 语义帧、工具结果 | `DialogueState` + 副作用 | < 20ms | **无模型（纯程序）** |
| ③ 决策层 | 决定下一步做什么 | 状态 + 候选动作 | `Action` | 50–100ms | 规则 + 策略 + LLM |
| ④ 生成层 | 把事实渲染成可播报的话 | 动作指令 + 可引用事实 | `GenerationResult` | 200–300ms | 模板 + 读法 + LLM + 断言 |

### 三条跨层不变量

1. **层间只传结构化数据，不传自然语言。**（生成层最终输出除外）
2. **模型只在需要泛化的地方出现。** 状态层一个模型都没有。
3. **每层输出都必须可校验。** 不可校验的输出等于没有契约。

---

## 2. 总体架构

### 2.1 模块划分

```
dialog_brain/
  contracts.py      # 四层数据契约 + 策略表（必填槽位、鉴权等级、信息增益、阈值）
  speech.py         # 口语化读法：金额/费率/日期/尾号
  nlu.py            # ① 理解层
  state_layer.py    # ② 状态层（纯函数 + 事件溯源 + 不变量 + 乐观锁）
  decision.py       # ③ 决策层
  generation.py     # ④ 生成层（模板 + 读法注入 + 断言）
  llm.py            # DeepSeek 真实 LLM 适配器（理解/规划/生成）
  evaluation.py     # 分层评测框架
  tools.py          # 确定性 mock 工具
  orchestrator.py   # 串联四层并记录逐层 trace
demo.py             # 端到端 trace 演示
eval_demo.py        # gold 场景集 + 评测入口
llm_demo.py         # DeepSeek 真实 API 冒烟演示
tests/              # 48 个单元测试
docs/
  semantic_frame.md # SemanticFrame 字段说明
  technical_design.md
```

### 2.2 一轮对话的数据流

```
用户文本
  │
  ▼
① UnderstandingLayer.understand(text, state_summary, turn_id)
  │   SemanticFrame（intent / slots / subject / references / ambiguity / asr）
  ▼
② state_layer.apply(state, frame) -> (new_state, effects)
  │   Effects：slot_updated / subject_switched / task_switched / auth_required ...
  ▼
③ DecisionLayer.decide(state, frame, text) -> Action
  │   call_tool | clarify | answer | escalate
  ├─ clarify  → state_layer.record_clarify() → GenerationLayer.render_clarify()
  ├─ escalate → GenerationLayer.render_escalate()
  ├─ answer   → GenerationLayer.generate()（如命中已有工具结果）
  └─ call_tool
        │ 记录 dispatched_version = state.version
        ▼
     tools.call(tool, args)
        │
        ▼
     ② state_layer.apply_tool_result(state, ToolResult(task_id, dispatched_version, tool, data))
        │  乐观锁：版本不匹配/任务非 active → 丢弃（stale_tool_result_dropped）
        ▼
     ③ DecisionLayer.decide_after_tool(state) -> Action(answer, fact_refs, template)
        │
        ▼
     ④ GenerationLayer.generate(state, action) -> GenerationResult
        │  模板渲染 / LLM 兜底 → assert_output() 断言收口
        ▼
     OutputSegment[]（分句 + atomic 标记）+ fact_bindings → TTS
```

注意：状态层不是流水线上的“一段”，而是**被动的、被调用的纯函数**：工具调用前调用一次（消费语义帧），工具返回后再调用一次（写回结果）。

---

## 3. 数据契约

所有契约定义在 `dialog_brain/contracts.py`。

### 3.1 策略表（全局单一事实来源）

| 表 | 内容 | 用途 |
|---|---|---|
| `INTENT_REQUIRED_SLOTS` | 各意图必填槽位（含 `subject`） | 理解层声明歧义、决策层判断澄清 |
| `INTENT_TOOL` | 意图 → 工具名 | 决策层候选动作生成 |
| `REQUIRED_AUTH` | 意图 → 最低鉴权等级（L0/L1/L2） | 状态层建任务门禁、决策层鉴权前置 |
| `INFERABLE_DEFAULTS` | 可默认推断的槽位（目前仅 `query_bill.bill_type=current`） | 决策层免澄清路径 |
| `SLOT_INFO_GAIN` | 槽位信息增益权重 | 澄清排序（`subject` 10 > `order_no` 8 > `amount` 6 > `bill_type` 3） |
| `SLOT_CANDIDATES` | 澄清选项（如 `bill_type: [本期, 上期]`） | 生成澄清话术 |
| `INTENT_ACCEPT_THRESHOLD` | 各意图校准接受阈值（90% 左右） | 低置信判定为歧义 |
| `FAST_PATH_INTENTS` / `FAST_PATH_MIN_CONF` | 快路径白名单与最低置信（0.85） | 决策层绕过 LLM |
| `MAX_TOOL_RETRIES` | 工具失败重试上限（2 次） | 升级转人工 |

### 3.2 四层契约摘要

| 契约 | 关键字段 |
|---|---|
| `SemanticFrame`（①输出） | `intent`、`slots`（`raw/normalized/span/source/confidence`）、`subject`（`type/id/evidence`）、`references`、`sentiment`、`ambiguity`、`asr`、`raw_text`。字段详解见 `docs/semantic_frame.md` |
| `DialogueState`（②状态） | `session_id`、`auth`、`subject_context(active/seen)`、`tasks[]`（`task_id/type/subject/status/slots/tool_results/resume_point/retry_count`）、`pending_confirm`、`version`、`event_log` |
| `Action`（③输出） | `action`、`tool/args`、`reason/risk/fallback/deadline_ms`、`slot/candidates`、`fact_refs/template`、`handoff`、`inferred` |
| `GenerationResult`（④输出） | `segments[{text, atomic}]`、`fact_bindings{口语文本 → fact_ref}` |

---

## 4. 各层详细设计

### 4.1 ① 理解层（`dialog_brain/nlu.py`）

**职责边界**：只做“听懂”，不做决定；输出必须显式声明哪里没懂。

**三级实现**：

| 级别 | 实现 | 处理内容 |
|---|---|---|
| L1 规则 | `_rule_intent` + `_extract_rule_slots` | 高频意图关键词；卡号 `尾号/后四位/卡号`、账单类型、订单号、金额正则；中文数字 → 阿拉伯数字；金额 → 分 |
| L2 小模型 | `SmallModelClassifier` Protocol | 规则未命中时的意图分类扩展点 |
| L3 LLM | `LLMUnderstander` Protocol + `DeepSeekUnderstander` | 规则未命中时做意图与槽位抽取（JSON mode） |

**关键机制**：

1. **ASR 修复保长**：`repair_asr()` 用等长词表替换（`帳單→账单`、`額度→额度` 等）并做全角数字转半角，保证字符偏移不变，`span` 在修复文本上仍然成立；修复记录写入 `frame.asr.repaired`。
2. **槽位归一化**：`_normalize_slot_value()` 统一 `card_no`（4 位数字）、`bill_type`（`current/previous`）、`order_no`（大写字母数字）、`amount`（分制整数字符串）。
3. **防槽位幻觉（代码校验）**：`_validate_llm_slot()` 要求 `raw` 非空、`span` 合法且 `raw_text[span[0]:span[1]] == raw`，并**丢弃模型给的 normalized、由 raw 重新归一化**。校验失败即丢弃并记录 `{"type": "dropped_hallucinated_slot"}`。
4. **显式主体优先**：如果本轮抽到 `card_no`，跳过错代词解析，避免“尾号五六七八**那张卡**”中的“那张”被误解成上一张卡。
5. **指代消解只读状态摘要**：`_resolve_references()` 匹配 `那张卡/那张/那笔/它` 等，优先解析到 `state.active_task` 的活跃主体，否则回退到最近挂起任务的 subject，并记录 `source` 供审计。
6. **主体派生**：`explicit`（用户明确说卡号）> `state`（指代或沿用当前主体）> 缺失。`resume_task` 意图不派生主体。
7. **歧义显式化**：输出 `missing_slot`、`low_confidence`、`unresolved_reference`、`dropped_hallucinated_slot`、`llm_output_invalid`；LLM 异常时 `nlu.py` 记录 `llm_unavailable` 并 fail-closed 为 `unknown`。
8. **ASR 修复示例**：`查一下帳單` → `查一下账单`，意图 0.94，缺 `subject/bill_type`，决策层按信息增益先问 `subject`。

### 4.2 ② 状态层（`dialog_brain/state_layer.py`）

**职责边界**：维护“这通电话现在处于什么状态”，只由程序写，**完全没有模型**。

**核心设计**：

1. **纯函数转换**：`apply(state, frame) -> (new_state, effects)`。内部深拷贝状态，不修改入参；返回新状态和副作用列表，便于单测、回放、审计。
2. **任务栈而非当前任务对象**：
   - 事件类型：`task_pushed` / `task_suspended` / `task_resumed` / `task_closed` / `slots_updated` / `clarify_requested` / `tool_result_recorded` / `task_failed` / `auth_updated`。
   - 切换主体或切换意图时：先 `task_suspended`（`resume_point` 保留为原值或 `await_reply`），再 `task_pushed` 新任务；**suspend ≠ close**。
   - `resume_task` 意图恢复最近挂起的任务，当前 active 任务被挂起，`subject_context.active` 切回被恢复任务主体。
3. **槽位挂在任务下**：天然避免跨任务污染。槽位值变化时 `_apply_event` 自动清空该任务 `tool_results`（旧参数缓存作废），并清除对应 `clarify:<slot>` 的 `resume_point`。
4. **主体是一等字段**：`Task.subject` 必填，所有任务（含挂起）都必须有主体。
5. **四条不变量**（`check_invariants`，每次提交后校验，违反抛 `InvariantViolation`）：
   - 最多 1 个 active 任务；
   - 所有未关闭任务必须有 `subject`；
   - `subject_context.active` 必须存在于未关闭任务的主体集合中；
   - active 任务的鉴权等级满足 `REQUIRED_AUTH[task.type]`。
6. **鉴权门禁前置**：`apply()` 在创建新任务前检查鉴权，不足时**不创建任务**并返回 `effects=[{"type":"auth_required"}]`，使不变量始终成立；`set_auth()` 降级鉴权同样受不变量约束。
7. **事件溯源与回放**：状态变更只走 `_apply_event()`；`_commit()` 为事件打上 `seq` 与 `version` 并写入 `state.event_log`；`replay(session_id, events, auth=...)` 从初始状态逐事件重建，结果与实时状态一致（评测中验证）。
8. **乐观锁写工具结果**：`apply_tool_result(state, ToolResult(task_id, dispatched_version, tool, data))`：任务不存在、非 active、或 `dispatched_version != state.version` 时直接丢弃并返回 `stale_tool_result_dropped`，防止打断后迟到的异步结果污染新任务。
9. **澄清/失败记账**：`record_clarify()` 写入 `resume_point=clarify:<slot>`；`record_tool_failure()` 累加 `retry_count`。
10. **状态摘要**：`state_summary()` 只暴露活跃主体、当前任务槽位、挂起任务列表等紧凑视图给理解层，不下发全量状态。

### 4.3 ③ 决策层（`dialog_brain/decision.py`）

**职责边界**：不生成语言，只输出动作。

**决策流水线**（`DecisionLayer.decide`）：

1. **① 风险与合规前置**（`_risk_precheck`）：规则匹配第三方账户查询、套现/洗钱/刷单、完整卡号/CVV/密码等，命中直接 `escalate`，**永远在模型和工具之前**。
2. **② 鉴权**：有效意图（上下文续轮/恢复时沿用 active 任务类型）所需鉴权不足 → `escalate(reason="auth_failed", handoff="human")`。
3. **② 重试与前置**：`retry_count >= 2` → `escalate(repeated_tool_failure)`；若当前任务已有工具结果且槽位未变，`_try_answer` 直接返回 `answer`（`fact_refs` + `template`）。
4. **澄清判断**：`_missing_slots` 计算缺失必填槽位；先应用 `INFERABLE_DEFAULTS`（如 `query_bill.bill_type=current`，记入 `Action.inferred`），仍缺失则 `choose_most_informative` 按信息增益选槽位，输出 `clarify(slot, candidates)`。
5. **③ 候选动作枚举**：`_enumerate_candidates` 按封闭动作空间用规则枚举 `call_tool`（参数由 `_build_tool_args` 从任务槽位与推断值构造）与 `escalate`。
6. **④ 快/慢路径路由**：
   - 快路径：`FAST_PATH_INTENTS` 白名单 + 置信度 ≥ 0.85（或上下文续轮/恢复），直接 `call_tool`，绕过 LLM；
   - 慢路径：只能由 `LLMPlanner`（DeepSeek 适配）从枚举候选中勾选，`_validate_planner_choice` 校验动作/工具/槽位必须匹配候选，非法选择回退默认候选。
7. **工具后决策**：`decide_after_tool` 依据最后一次工具结果和 `ANSWER_TEMPLATES` 生成 `answer`，`fact_refs` 格式为 `<task_id>.result.<field>`。

**已覆盖流程**：查账单纯快路径、主体切换挂起、多轮澄清闭环、鉴权失败升级、合规否决、工具失败重试升级、恢复挂起任务。

### 4.4 ④ 生成层（`dialog_brain/generation.py` + `speech.py`）

**职责边界**：只负责“怎么说”，绝不负责“说什么”。

**生成流程**：

1. **事实池组装**（`build_fact_pool`）：依据 `action.fact_refs` 用 `resolve_fact()` 从任务工具结果取值，经 `FACT_FIELD_RENDERERS` 转为**口语化字段**：
   - `bill_amount / refund_amount / available_limit / total_limit` → `amount_fen_to_speech`
   - `due_date` → `date_to_speech`
   - `status` → 退款状态口语标签（处理中 / 已到账 / 退款失败）
   - 同时从任务主体生成 `card_tail_spoken`，账单类任务生成 `bill_period_spoken`（本期/上期）。
   - 模型/模板永远拿不到原始数字（如 115000 分），也就没有算错、四舍五入的机会。
2. **模板优先**：`bill_summary`、`limit_summary`、`refund_submitted`、`refund_progress`、`loss_reported` 五个模板；每段显式标记 `atomic`（金额/日期/尾号/额度句强制不可打断）。
3. **LLM 兜底**：无模板或模板渲染失败时走 `LLMGenerator`（DeepSeek 适配），只传入口语化 `fact_pool` 与 `template/fact_refs`；若输出含事实值，强制该段 `atomic=True`。
4. **读法模块自研**（`speech.py`，不依赖 TTS 厂商 TN）：
   - `int_to_chinese`：支持万/亿分组、零的省略与补零、去“一十”前缀（12→十二，1150→一千一百五十）；
   - `amount_fen_to_speech`：元/角/分三段式、整额加“整”、`零` 的正确位置（115000→一千一百五十元整；115005→一千一百五十元零五分）；
   - `rate_bps_to_speech`：基点 → 万分之 X（5→万分之五，5.5→万分之五点五）；
   - `date_to_speech`：`2025-12-25` → 十二月二十五号；
   - `tail_spoken`：`5678` → 五六七八。
5. **事实绑定**：`fact_bindings` 记录 `口语文本 → fact_ref`（如 `"一千一百五十元整": "t2.result.bill_amount"`），是可审计的物理基础。
6. **代码断言收口**（`assert_output`，不靠 judge）：
   - 事实一致性：提取输出中所有数字 token（阿拉伯数字和中文数词），必须能子串匹配到事实池中的某个口语值；
   - 主体一致性：输出中所有 4 位尾号（中文或阿拉伯）必须等于当前任务主体尾号；
   - 合规词：拦截 `保证/肯定能/一定能/绝对/毫无疑问/百分百`；
   - 长度：总播报 ≤ 60 字；
   - 绑定一致性：每个 binding 的口语文本必须真实出现在输出中。
7. **fail-closed**：编排层捕获 `GenerationAssertionError` / `GenerationError`，绝不播报未验证事实，改为转人工话术。
8. **非回答话术**：澄清模板（`CLARIFY_TEMPLATES`，含 `intent/order_no/amount/bill_type/subject`）、升级模板（`ESCALATE_TEMPLATES`，按 reason 区分）、工具错误模板，同样经过断言。

### 4.5 编排层（`dialog_brain/orchestrator.py`）

- `Orchestrator.handle_turn(text, turn_id)` 串联四层，维护 `self.state`，返回 `TurnResult`（frame、最终 action、output、state、effects、逐层 trace、总耗时）。
- 各分支处理：`clarify`（记录澄清挂起 + 渲染）、`call_tool`（记录 `dispatched_version` → 调工具 → 乐观锁写回 → 工具后决策 → 生成）、`answer`、`escalate`。
- 工具异常捕获后记录失败；`retry_count >= 2` 升级为 `repeated_tool_failure`，否则返回 `retry_notice` 与重试话术。
- 生成断言失败 fail-closed 转人工。
- `demo.py` 演示多轮 trace（含第 3 轮 `我要挂失` 因 L1 不足 L2 直接 `auth_failed` 升级）。

---

## 5. DeepSeek 真实 LLM 集成（`dialog_brain/llm.py`）

### 5.1 配置

| 环境变量 | 必填 | 默认 | 说明 |
|---|---|---|---|
| `DEEPSEEK_API_KEY` | 是 | — | Bearer 鉴权 |
| `DEEPSEEK_BASE_URL` | 否 | `https://api.deepseek.com` | OpenAI 兼容地址 |
| `DEEPSEEK_MODEL` | 否 | `deepseek-flash` | 模型名 |
| `DEEPSEEK_TIMEOUT_S` | 否 | 20 | 请求超时 |

### 5.2 客户端 `DeepSeekClient`

- 使用标准库 `urllib.request`，POST `/chat/completions`；
- 请求体固定：`model`、`messages`、`temperature=0`、`response_format={"type":"json_object"}`、`thinking={"type":"disabled"}`、`stream=False`；
- 408/409/429/5xx、网络错误/超时按 `max_retries`（默认 1）重试；`finish_reason=length`、空内容、非法 JSON 抛 `DeepSeekAPIError`；
- 解析容忍 markdown 代码围栏包裹的 JSON；
- `transport` 参数可注入，便于离线单测。

### 5.3 三个适配器与安全边界

| 适配器 | 实现层 | 接口 | 安全边界 |
|---|---|---|---|
| `DeepSeekUnderstander` | ① | `extract(text, summary)` | JSON mode + 完整 schema prompt；**span 由适配器确定性锚定**：模型给的偏移错误时按 `raw` 在原文唯一位置重算；`raw` 不存在或多次出现则置非法 span `[0,0]` 交给层①丢弃；非法意图名归为 `unknown` |
| `DeepSeekPlanner` | ③ | `choose(summary, candidates)` | 只能从枚举候选中选，`DecisionLayer` 二次校验动作/工具/槽位，非法结果回退默认候选 |
| `DeepSeekGenerator` | ④ | `generate(action, fact_pool)` | 只看到口语化事实池，不传原始数字；输出必须过 `assert_output` 断言，伪造数字/串主体/违规词会被拦截 |

- `build_deepseek_components()` 一键构建①/③/④层（②层保持纯程序、不变）。
- NLU 调用 LLM 抛异常时 fail-closed 为 `unknown` 并记录 `llm_unavailable`，不会中断会话。
- 实测（`llm_demo.py`）：`deepseek-flash` 正确输出 `query_bill` + 卡号槽位；规划器从候选中选出 `call_tool`；生成器输出口语化分句且 `atomic=true`；真实网络下理解层约 820ms（其余层 <1ms）。

---

## 6. 评测体系（`dialog_brain/evaluation.py` + `eval_demo.py`）

原则：**越靠近事实的层，越用代码断言验证**，而非 LLM judge。

### 6.1 指标与阈值

| 层 | 指标 | 阈值 | 判定方式 |
|---|---|---|---|
| 理解 | `intent_accuracy` / `intent_macro_f1` | 0.95 / 0.90 | gold 标注对比 |
| 理解 | `slot_f1` | 0.95 | `(name, normalized)` 集合 micro-F1 |
| 理解 | `slot_span_validity` | 1.00 | 代码断言 `raw_text[span]==raw` |
| 理解 | `subject_accuracy` / `reference_accuracy` | 0.95 / 0.95 | gold 对比 |
| 理解 | `ambiguity_recall` / `ambiguity_precision` | 0.95 / 0.90 | 缺失槽位集合对比 |
| 理解 | `asr_repair_accuracy` | 1.00 | 修复记录存在性 |
| 状态 | `invariant_violations` | 0 次 | `check_invariants` |
| 状态 | `state_assertion_pass_rate` | 1.00 | 每轮状态期望（任务状态/主体/槽位/resume_point） |
| 状态 | `task_resume_success` | 1.00 | 恢复后 active 任务检查 |
| 状态 | `event_replay_exact` | 1.00 | `replay(event_log)` 与实时状态完全一致 |
| 状态 | `stale_result_dropped` | 1.00 | 乐观锁探针 |
| 决策 | `action_accuracy` | 0.95 | 最终动作对比 |
| 决策 | `tool_args_accuracy` | 0.95 | trace 中 call_tool 的 tool+args 对比 |
| 决策 | `inference_accuracy` | 1.00 | `Action.inferred` 对比 |
| 决策 | `clarify_accuracy` | 1.00 | 该问时问了且槽位正确 |
| 决策 | `escalation_reason_accuracy` | 1.00 | 升级原因对比 |
| 生成 | `output_contains_accuracy` | 0.95 | 关键口语片段包含检查 |
| 生成 | `fact_binding_accuracy` / `atomic_flag_accuracy` | 1.00 / 1.00 | 绑定与分句标记对比 |
| 生成 | `banned_word_violations` / `subject_mismatch_violations` | 0 次 | 断言复检 |
| 生成 | `length_compliance` / `binding_traceability` | 1.00 / 1.00 | 长度与绑定落文检查 |

### 6.2 场景集与结果

`eval_demo.py` 内置 11 个场景、18 轮对话：查询账单、主体切换挂起、多轮澄清闭环、L1 挂失鉴权失败、第三方查询合规否决、ASR 修复、指代消解、恢复挂起任务、查询额度、工具两次失败升级、L2 挂失成功。

当前结果：**26 项指标全部 PASS**（`scenarios=11 turns=18 overall=PASS`，退出码 0）。支持 `--json` 输出 CI 可消费报告。

---

## 7. 测试与验证

| 测试文件 | 覆盖内容 | 数量 |
|---|---|---|
| `tests/test_layers.py` | 读法模块、理解层契约/ASR/指代/幻觉拦截、状态层挂起/恢复/乐观锁/缓存失效/不变量/重放、决策风险否决/鉴权/信息增益/推断/planner 约束、生成断言、端到端 trace/澄清闭环/恢复/工具失败 | 30 |
| `tests/test_evaluation.py` | 评测框架默认场景全过、错误 gold 能被识别、退款进度与 L2 挂失流程 | 4 |
| `tests/test_llm.py` | 环境配置、请求体 JSON mode、重试/截断/空输出、span 锚定、幻觉丢弃、planner 慢路径、generator 断言拦截、LLM 异常 fail-closed | 14 |

运行结果：`python3 -m unittest discover -s tests` → **48 个测试全部通过**。

可运行命令：

```bash
python3 demo.py                        # 端到端 trace（含主体切换与 L1 挂失升级）
python3 eval_demo.py                   # 分层评测，退出码 0=全部达标
python3 llm_demo.py                    # DeepSeek 真实 API 冒烟（需 DEEPSEEK_API_KEY）
python3 -m unittest discover -s tests -v
```

文档第二轮 trace 关键输出与实现一致：
- 状态：`t1 suspended (resume_point=await_reply)`，`t2 active CARD_5678`，`version` 递增；
- 决策：`query_bill(card_no=5678, bill_type=current)`，`inferred={"bill_type":"current"}`；
- 生成：`尾号五六七八这张卡，` / `本期应还一千一百五十元整，`（atomic）/ `最后还款日是十二月二十五号。`；
- 绑定：`{"一千一百五十元整":"t2.result.bill_amount", "十二月二十五号":"t2.result.due_date"}`。

---

## 8. 扩展点与已知限制

### 扩展点
- **ASR / TTS 接入**：在 `Orchestrator.handle_turn` 外层接流式 ASR final 结果，TTS 按 `segments` 与 `atomic` 做打断控制；播放层已提供 `PlaybackController`（atomic 延迟打断/chunk 边界立即打断/审计位置）与 `EchoCoordinator`（AEC 参考信号与 mic 清洗、半双工门控、ASR partial/final 触发 barge-in），见 `dialog_brain/playback.py`。
- **真实工具**：替换 `MockTools`，保持返回 dict；异步返回时携带 `task_id` 和派发时 `version` 走乐观锁。
- **真实小模型**：实现 `SmallModelClassifier` 注入 `UnderstandingLayer`。
- **状态持久化**：`DialogueState.to_dict()` 可做快照，`event_log` 可落库；`replay` 支持回滚与审计。
- **策略配置化**：`contracts.py` 中各策略表可外置为版本化配置（灰度、按业务线差异化）。
- **多意图拆分**：可在 L3 prompt 扩展为多意图数组，再在状态层顺序应用。

### 已知限制（如实说明）
- 目前 `reply` 的澄清续轮依赖“意图 unknown + 槽位抽取”，不理解复合句子；未实现 `pending_confirm` 确认流程（字段保留未用）。
- `pending_confirm`、`task_closed` 事件处理器已存在，但编排流程尚未在任务完成后自动 close 任务（便于演示恢复缓存结果）。
- `report_loss`/`query_refund_progress` 已补模板；部分工具（如 `query_refund_progress`）的订单号口语化未输出，评测场景未覆盖其完整端到端。
- 中文数词解析仅支持 L1 阿拉伯数字金额（如“300元”）；中文金额说法（“三百元”）归为 unknown 槽位需由 LLM/后续规则补充。
- 真实 DeepSeek 调用延迟约 800ms+，超出文档理想 100–150ms 预算；生产需结合本地缓存/小模型/快路径策略控制调用比例。
- 评测为 11 个场景的小型黄金集，尚未接入线上回放与分意图统计报表。
