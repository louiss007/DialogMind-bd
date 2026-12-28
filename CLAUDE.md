# CLAUDE.md

本项目是金融语音客服「对话大脑」四层架构的实现，附带独立的自研 ASR / TTS 模块服务。
文档与代码注释以中文为主。详细架构见 `docs/technical_design.md`，进展/待办见 `docs/handoff.md`。

## 目录结构

```
dialog_brain/          # 四层对话大脑（纯标准库，根测试 87 个）
  contracts.py         # 四层数据契约 + 策略表（必填槽位/鉴权/信息增益/阈值）
  nlu.py               # ①理解层（规则 / 小模型 Protocol / LLM Protocol）
  state_layer.py       # ②状态层（纯函数、事件溯源、不变量、乐观锁）
  decision.py          # ③决策层（风险→鉴权→澄清→候选枚举→快慢路径）
  generation.py        # ④生成层（模板/LLM兜底/断言）；speech.py 口语化读法
  asr.py               # ASRResult / ASRStream / MockASR
  tts.py               # TTSChunk / TTSStream / MockTTS / synthesize_generation
  playback.py          # PlaybackController（atomic 打断）+ EchoCoordinator（AEC/半双工/参考信号）
  server.py            # 对话大脑 HTTP 服务（python3 -m dialog_brain；/healthz、/v1/dialog/turn）
  llm.py               # DeepSeek 适配器（理解/规划/生成）
  evaluation.py        # 分层评测指标
  orchestrator.py      # 串联四层 + 逐层 trace + ASR 流入口
asr_service/           # 自研 ASR 服务（src layout，测试 34 个）
  src/asr_service/     # 引擎、VAD、特征、解码、后端（scripted/onnx_ctc/funasr）、server、适配器
tts_service/           # 自研 TTS 服务（src layout，测试 47 个）
  src/tts_service/     # 文本前端、引擎、后端（mock/sherpa_onnx）、server、适配器
docs/                  # 技术方案、契约说明、接入指南、部署指南、交接文档
scripts/               # 服务部署与启动脚本（deploy_asr/tts/dialog_brain/all.sh）
tests/                 # dialog_brain 根测试
```

## 常用命令

```bash
# 测试（三套分开跑）
python3 -m unittest discover -s tests                # dialog_brain 87
python3 -m unittest discover -s asr_service/tests    # ASR 服务 34
python3 -m unittest discover -s tts_service/tests    # TTS 服务 47

# 评测 / 演示
python3 eval_demo.py                                 # 分层评测（必须全 PASS）
python3 demo.py                                      # 四层 trace 演示
python3 llm_demo.py                                  # DeepSeek 真实 API（需环境变量 key）
python3 asr_demo.py ; python3 tts_demo.py
python3 playback_demo.py                             # 播放控制：atomic 打断 + AEC/半双工协同
python3 asr_service/scripts/demo_stream.py
python3 asr_service/scripts/funasr_smoke.py          # FunASR 真实模型
python3 asr_service/scripts/e2e_demo.py [--tts]      # ASR 服务 ↔ 对话大脑
python3 tts_service/scripts/e2e_demo.py              # TTS 服务（mock）↔ 对话大脑
python3 tts_service/scripts/sherpa_smoke.py          # sherpa-onnx 真实 TTS
~/.cache/tts_models/cosyvoice_venv/bin/python tts_service/scripts/cosyvoice_smoke.py  # CosyVoice 2 真实 TTS（GPU）

# 启动服务（推荐用部署脚本，详见 docs/deployment.md）
scripts/deploy_all.sh up       # asr -> tts -> dialog_brain；stop/status/restart/logs 同理
scripts/deploy_asr.sh up       # 单服务；dialog_brain / tts 同名脚本
# 手动启动
ASR_CONFIG=asr_service/configs/funasr.json PYTHONPATH=asr_service/src python3 -m asr_service
TTS_CONFIG=tts_service/configs/sherpa_onnx.json PYTHONPATH=tts_service/src python3 -m tts_service
PYTHONPATH=. python3 -m dialog_brain
```

### 测试注意事项
- service 测试必须用 `discover -s <dir>/tests`；不要用 `python3 -m unittest asr_service.tests...`，根目录同名命名空间目录会遮蔽 `src/` 包。
- 测试文件自行把 `src/` 与仓库根加入 `sys.path`；沿用此方式。

## 必须遵守的架构约束

1. **层间只传结构化数据**，不下传自然语言（生成层最终输出除外）。
2. **状态层无模型**：`state_layer.apply` 是纯函数；所有变更经 `_apply_event`；保持 4 条不变量恒真；工具结果写入必须走 `ToolResult(task_id, dispatched_version, ...)` 乐观锁。
3. **任务栈语义**：切换主体/意图是 suspend 而不是覆盖；槽位挂在任务下；`subject` 是一等字段。
4. **理解层防槽位幻觉**：LLM 槽位必须 `raw_text[span] == raw`，否则丢弃；`repair_asr` 词表替换必须**等长**（否则 span 失效）。
5. **生成层只引用事实**：`fact_refs` 指定事实，`speech.py` 负责口语化（金额/费率/日期/尾号），模板/LLM 拿不到原始数字；`assert_output` 断言（事实/主体/合规词/长度/绑定）失败必须 fail-closed 转人工。
6. **TTS 禁止二次 TN**：`enable_tn=true` 必须拒绝（生成层文本已口语化）；CosyVoice 后端同样必须传 `text_frontend=False`。`atomic=true` 分句不可打断（播放中 barge-in 延迟到该句 `is_final` 播完再停），`atomic=false` 在 chunk 边界响应 barge-in；由 `PlaybackController` 调用 `TTSStream.cancel()` 并丢弃后续分片。
7. **决策层顺序**：风险合规规则一票否决 → 鉴权 → 重试上限 → 已有工具结果直接回答 → 澄清（信息增益排序）→ 候选枚举 → 快/慢路径；LLM 只能从枚举候选中选择。
8. **协议**：
   - ASR WebSocket：配置→`ready`；二进制音频→partial/final→`{"type":"ack"}`；`eos` 结束。
   - TTS WebSocket：配置→`ready`；`segment`→JSON 元数据帧+二进制音频帧成对；`cancel`→`cancelled`；`finish`→`done`。
   - 修改协议需同步更新 Remote 适配器与对应测试。

## 扩展指引

- **加意图/工具/模板**：策略表在 `contracts.py`；决策 `ANSWER_TEMPLATES` 在 `decision.py`；模板与口语化字段在 `generation.py`；工具 mock 在 `tools.py`。
- **新 ASR 后端**：实现 `StreamingBackend`（`accept_features`）或 `RawAudioStreamingBackend`（`requires_raw_audio=True` + `accept_audio`）；在 `asr_service/.../engine.py:default_backend_factory` 注册。
- **新 TTS 后端**：实现 `TTSBackend`（`prepare` + `synthesize_unit` 返回 PCM16 bytes 分片）；在 `tts_service/.../engine.py:default_backend_factory` 注册。
- **改契约字段**：同步更新测试与文档（`docs/semantic_frame.md`、`docs/technical_design.md`）。

## 环境、分支与模型

- 当前开发分支：`dev_zhengfu_20261222`（`master` 落后）。确认分支后再提交/合并。
- 真实 LLM：`DEEPSEEK_API_KEY` 从环境变量读取，**绝不写入仓库/日志/文档**。
- FunASR 模型缓存：`~/.cache/modelscope/hub/models/iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online`（模型名 `paraformer-zh-streaming`）。
- sherpa-onnx TTS 模型：`~/.cache/tts_models/vits-piper-zh_CN-xiao_ya-medium-int8`（配置 `tts_service/configs/sherpa_onnx.json`）；⚠️ 该示例模型 MODEL_CARD 为 **Non-commercial**，仅本地验证，生产须替换为许可清晰的模型或自研模型。
- CosyVoice 2：代码仓库 `~/.cache/tts_models/CosyVoice`（含 `third_party/Matcha-TTS` 子模块），模型 `~/.cache/tts_models/CosyVoice2-0.5B`（`iic/CosyVoice2-0.5B`，配置 `tts_service/configs/cosyvoice2.json`）；真实推理需独立依赖环境 `~/.cache/tts_models/cosyvoice_venv`（Python 3.11 + torch CUDA）；代码 Apache-2.0，权重/参考音色商用许可须核对。后端始终传 `text_frontend=False`（禁止二次 TN），音色支持 `zero_shot`（prompt_wav+prompt_text）/`instruct2`/`sft`。
- 模型均懒加载（首次请求包含加载时间）；CPU 上 FunASR RTF 偏高、TTS 首包约 2s，生产需预热/GPU/量化。
- 依赖：Python 3.13 + numpy/scipy/fastapi/uvicorn/websockets/httpx + funasr 1.5.0 + sherpa-onnx（torch/onnxruntime 已装）。

## 已知限制与后续

详见 `docs/handoff.md` 第 6 节：真实 AEC/电话网关播放 sink 接入与打断时延评测、TTS 预热/缓存/许可合规模型、ASR 低置信策略与热词、任务关闭生命周期、中文金额规则等。
