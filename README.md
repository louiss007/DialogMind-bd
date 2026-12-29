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
python3 asr_demo.py                    # Mock ASR 流式演示
python3 tts_demo.py                    # Mock TTS 分段音频演示
python3 playback_demo.py               # 播放控制：atomic 打断 + AEC/半双工协同演示
python3 -m unittest discover -s tests -v
python3 -m unittest discover -s asr_service/tests -v   # 自研 ASR 服务测试
python3 asr_service/scripts/demo_stream.py             # 自研 ASR 流式演示
python3 asr_service/scripts/funasr_smoke.py            # FunASR 真实模型冒烟（需 funasr）
python3 asr_service/scripts/e2e_demo.py                # ASR 服务端 ↔ 对话大脑联调（scripted）
python3 asr_service/scripts/e2e_demo.py --tts          # 同上，TTS + FunASR 真实模型
python3 tts_service/scripts/e2e_demo.py                # TTS 服务端 ↔ 对话大脑联调（Mock 后端）
python3 tts_service/scripts/sherpa_smoke.py            # 真实 sherpa-onnx TTS 联调（需 sherpa-onnx）
python3 -m unittest discover -s tts_service/tests -v   # 自研 TTS 服务测试

# 服务部署与启停（详见 docs/deployment.md）
scripts/deploy_all.sh up       # 部署并启动 asr / tts / dialog_brain
scripts/deploy_all.sh status   # 查看三个服务状态
scripts/deploy_all.sh stop     # 停止三个服务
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
  tts.py            # TTS 契约（TTSChunk/TTSStream）+ MockTTS + GenerationResult→音频链路
  playback.py       # PlaybackController（atomic 打断）+ EchoCoordinator（AEC/半双工/参考信号）
  evaluation.py     # 分层评测框架（metrics + 阈值 + 报告）
  llm.py            # DeepSeek 真实 LLM 适配器（理解/规划/生成）
  asr.py            # ASR 契约（ASRResult/ASRStream）+ MockASR 回放适配器
  tools.py          # 确定性 mock 工具
  orchestrator.py   # 串联四层并记录逐层 trace（含 ASR 流入口）
  server.py         # 对话大脑 HTTP 服务（GET /healthz、POST /v1/dialog/turn）
  __main__.py       # python3 -m dialog_brain 入口
demo.py             # 端到端 trace 演示
eval_demo.py        # gold 场景集 + 评测入口
llm_demo.py         # 真实 DeepSeek API 冒烟演示
asr_demo.py         # Mock ASR 流式演示
tts_demo.py         # Mock TTS 分段音频演示
playback_demo.py    # 播放控制：atomic 打断 + AEC/半双工协同演示
tests/test_layers.py
tests/test_evaluation.py
tests/test_llm.py
tests/test_asr.py
tests/test_tts.py
tests/test_playback.py
docs/semantic_frame.md  # SemanticFrame 字段说明
docs/dialogue_state.md  # DialogueState 字段说明
docs/action.md          # Action 字段说明
docs/generation_result.md # GenerationResult 字段说明
docs/technical_design.md # 技术方案文档
docs/asr_integration.md  # ASR 接入准备与改造指南
docs/tts_integration.md  # TTS 接入准备与改造指南
docs/handoff.md          # 项目交接文档（进展/运行/待办/注意事项）
docs/deployment.md       # 服务部署与启停指南（端口/脚本/环境变量/接口）
scripts/                 # 服务部署与启动脚本（deploy_asr/tts/dialog_brain/all.sh）
asr_service/             # 自研 ASR 模块服务（独立目录，见其 docs/technical_design.md）
tts_service/             # 自研 TTS 模块服务（独立目录，见其 docs/technical_design.md）
```

## 接入 DeepSeek（真实 LLM）

环境变量：

| 变量 | 必填 | 默认值 | 说明 |
|---|---|---|---|
| `DEEPSEEK_API_KEY` | 是 | — | API Key（`Authorization: Bearer`） |
| `DEEPSEEK_BASE_URL` | 否 | `https://api.deepseek.com` | OpenAI 兼容地址 |
| `DEEPSEEK_MODEL` | 否 | `deepseek-flash` | 模型名 |

适配器（`dialog_brain/llm.py`，纯标准库 `urllib`）：

- `DeepSeekUnderstander`：理解层 L3，JSON 输出模式（`response_format={"type":"json_object"}`，`thinking={"type":"disabled"}`）；槽位 `span` 由适配器确定性锚定到原话，原话里找不到的槽位交给层①丢弃
- `DeepSeekPlanner`：决策层慢路径，只能从枚举候选中选
- `DeepSeekGenerator`：生成层兜底，只看到口语化 `fact_pool`，输出继续过层④代码断言
- `build_deepseek_components()`：一键构建 ①/③/④ 层（层②保持纯程序）

```bash
python3 llm_demo.py    # 真实 API 冒烟：理解/规划/生成三个适配器 + 编排流程
```
