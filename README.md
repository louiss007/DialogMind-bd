# DialogMind-bd

金融语音客服「对话大脑」四层架构的最小可运行 Python 实现（纯标准库）。

四层之间只传结构化契约数据，不传自然语言：

| 层 | 模块 | 输入 → 输出 | 关键设计 |
|---|---|---|---|
| ① 理解层 | `dialog_brain/nlu.py` | 文本 + 状态摘要 → `SemanticFrame` | L1 规则/L2 小模型接口/L3 LLM 接口；槽位 `span` 必须回切原话，否则丢弃（防幻觉）；显式声明 `ambiguity`；指代从状态摘要解析 |
| ② 状态层 | `dialog_brain/state_layer.py` | 状态 + 语义帧 → 新状态 + 副作用 | 纯函数、无模型；任务栈 `push/suspend/resume`；槽位挂在任务下；`subject` 一等字段；更新后校验 4 条不变量；事件溯源 `replay()`；工具结果乐观锁（`task_id` + `version` 不符即丢弃） |
| ③ 决策层 | `dialog_brain/decision.py` | 状态 + 候选动作 → `Action` | 风险合规一票否决 → 鉴权/前置条件 → 候选动作枚举 → 快/慢路径路由；澄清用信息增益排序；LLM 只能从枚举候选中选择 |
| ④ 生成层 | `dialog_brain/generation.py` | 动作指令 + 可引用事实 → `GenerationResult` | 模板优先、LLM 兜底；只注入口语化字段（模型碰不到原始数字）；`speech.py` 自研读法（元角分/整/零/万分之/日期/尾号）；分句 `atomic` 标记；`fact_bindings` 可追溯；代码断言收口（事实一致/主体一致/合规词/长度） |
| 评测 | `dialog_brain/evaluation.py` | gold 场景集 → 分层指标报告 | 理解/状态/决策/生成四层指标；状态与事实类指标以确定性断言为准；阈值 pass/fail |

## 运行

```bash
python3 demo.py                        # 复现文档中的端到端 trace
python3 eval_demo.py                   # 运行分层评测（退出码 0=全部达标）
python3 -m unittest discover -s tests -v
```

## 目录

```
dialog_brain/
  contracts.py      # 四层数据契约 + 策略表（必填槽位、鉴权等级、信息增益等）
  speech.py         # 金额/费率/日期/尾号口语化读法（自研，不依赖 TTS TN）
  nlu.py            # ① 理解层
  state_layer.py    # ② 状态层（纯函数 + 事件溯源 + 不变量）
  decision.py       # ③ 决策层
  generation.py     # ④ 生成层（模板 + 断言）
  evaluation.py     # 分层评测框架（metrics + 阈值 + 报告）
  tools.py          # 确定性 mock 工具
  orchestrator.py   # 串联四层并记录逐层 trace
demo.py             # 端到端 trace 演示
eval_demo.py        # gold 场景集 + 评测入口
tests/test_layers.py
tests/test_evaluation.py
docs/semantic_frame.md  # SemanticFrame 字段说明
```
