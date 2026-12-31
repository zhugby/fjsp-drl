# HGNN-PPO 业务柔性作业车间排程系统

本项目使用业务实例 JSON、确定性约束解码、候选动作掩码、HGNN 图编码和 PPO 策略完成车间排程。当前覆盖常规工序、球磨喷雾联排、拌胶和烧结批处理，提供独立排程校验、训练日志、结果对比与交互甘特图。

## 日常使用

在 PyCharm 中选择项目现有 Python 环境，直接运行根目录的 `run_b_fjsp_experiment.py`。文件顶部 `MODE="train"` 执行训练，`MODE="evaluate"` 只评估新实例。当前入口默认 `compare_operators`，用现有7个训练demo对比旧策略和基础组批算子，固定模型、奖励和F1基准，不启动训练。训练参数仍为种子 0、两个阶段各 50 次更新、每次 256 步、每 5 次评估一次。

训练模式只读取 `data_b_fjsp/train/`，自动完成两阶段训练、规则和模型对照、最终排程选优、模型保存、学习曲线与甘特图导出。开发验证脚本无需在每次训练前手动运行。

评估模式由 `EVALUATION_CHECKPOINT` 指定阶段二模型，`TEST_PATH` 指向 `data_b_fjsp/test/`。它使用训练时的词表和缩放，在 10 个未见的合成实例上运行贪心、采样和规则对照，不更新模型或拟合测试词表。报告和甘特图输出到 `save/b_fjsp_generalization/<时间戳>/`。PPO 自身成功率与规则兜底后的完整交付率分开展示。新实例 F1 上限由独立固定规则生成，不复用训练实例的上限或测试证明排程。

两种模式结束时都会在控制台打印算法耗时、图表导出耗时以及本次调用总耗时（秒和分钟）。训练算法耗时包含两阶段训练、评估、选优和模型/日志保存；泛化算法耗时包含模型加载、规则基准、推理、选优和验收。总耗时还包含数据加载与报告、图表输出，泛化的分项耗时也保存到 `summary.json`。

训练算法耗时会在训练返回后立即刷新到控制台，早于曲线和甘特图导出；各阶段结束也会打印本阶段耗时。直接使用 `train_b_fjsp_ppo.py` 时同样打印阶段一、阶段二及完整调用耗时。历史运行的训练耗时可查看 `seed_*/run_status.json` 中的 `elapsed_seconds`。

需要一次运行完成训练和泛化时，设置 `MODE="train_evaluate"`。程序先训练并导出训练甘特图，再用本次每个种子的 `POST_TRAIN_CHECKPOINT`（默认 `stage2_latest.pt`）评估 test。该模式不使用手动配置的历史 `EVALUATION_CHECKPOINT`，也不根据测试结果挑选模型。泛化输出位于本次训练目录的 `generalization/seed_*/`，控制台分别打印训练、逐种子泛化及整体耗时。

阶段一优化换洗目标 F1。统一入口的新实验默认 `CONFIG.stage2_mode="soft_terminal"`：阶段二每步奖励为 `−ΔF2/K3`，完整终局额外扣除 `f1_violation_penalty × max(0, F1−基准F1)`。训练采样中，此模式关闭 F1 目标掩码和提交后超限提前结束，允许超基准的完整轨迹参与 PPO 更新；步数/时间截断不冒充完整终局。最终交付仍使用 F1 上限和字典序保护。有限软惩罚不能保证模型自身的 F1 永不退化。

需要对照旧训练奖励时设置 `CONFIG.stage2_mode="hard_limit"`，训练采样保留原有 F1 目标掩码、超限检查和失败惩罚。两种模式都按实例计算失败惩罚；软模式的失败下界也包含可能的终局 F1 惩罚。奖励模式与系数写入 `stage_config.jsonl` 和 checkpoint，旧 checkpoint 缺少模式字段时恢复为硬模式。

## 训练奖励与推理保护独立配置

`CONFIG.stage2_mode` 只决定训练的奖励与约束口径；`CONFIG.inference_f1_target_mask=True` 单独保护贪心、采样、训练中的模型评估和泛化推理。训练采样器不传推理覆盖配置，因此可以保持软奖励探索；评估/推理开启保护时，按投影 F1 屏蔽超限动作，并保留提前超限检查。它不会把软奖励对象改写成硬奖励，也不会改变 eta 或 F2 缩放。

公开配置为 `InferenceConfig(f1_target_mask=True/False/None)`：True 开启推理保护；False 同时关闭目标掩码与超限提前结束，形成真正的无保护对照；None 继承奖励配置的旧执行行为。阶段一始终不受此开关影响。无论推理开关是否开启，最终交付仍检查 F1 基准并保留独立校验和规则兜底。

推理配置单独写入 checkpoint，恢复训练后仍仅用于评估。旧 checkpoint 缺字段时默认 None，避免悄悄改变历史执行语义；统一入口的 `evaluate` 模式会按顶部 CONFIG 显式覆盖。评估 CSV 同时记录 `stage2_mode`、`inference_f1_target_mask`、`effective_f1_target_mask` 和 `effective_f1_limit_enforced`，区分训练奖励与实际执行的保护。

### 只比较现有模型，不重新训练

在同一个 `run_b_fjsp_experiment.py` 中设置 `MODE="compare_inference"`，在 `INFERENCE_CHECKPOINTS` 配置 old/new 模型。程序在原有 7 个 train 和 10 个 test 上运行“旧模型/新模型 × 掩码关闭/开启”四个分支。每个实例只用固定规则生成一次共享基准，所有分支使用同一候选配置、回合预算、F1 上限与评估种子。模型和词表冻结，不保存新模型，不读取测试证明排程，也不根据 test 结果选参数。

输出目录为 `save/b_fjsp_inference_comparisons/<时间戳>/`：

- `report.md`、`summary.json`：各分支的物理完整率、满足 F1 的轨迹率、最终交付与基准使用率。
- `train|test/old|new/mask_off|mask_on/`：原始评估 CSV、独立校验后的精确排程、选优来源与甘特图。
- `train|test/old|new/comparison_mask/`：同一模型开启保护前后的逐案例差异。
- `train|test/comparison_models_mask_on/`：前两个模型在相同保护下的逐案例差异。
- `shared_baselines.jsonl`：每实例的固定规则基准记录。
- `gantt/index.html`：所有分支甘特图的总导航；控制台同时输出本次调用耗时。

有掩码不保证每条轨迹都能完成：局部动作满足 F1 预算，后续仍可能搜索失败。无掩码则可能完整但超 F1。因此先比较满足 F1 的模型轨迹和最终字典序目标，不能只比较物理完整数。

## 阶段二 η 第一轮奖励对照

在现有 `run_b_fjsp_experiment.py` 中设置 `MODE="compare_rewards"`。`REWARD_CONFIG` 默认 η 为 1、10、30、100，固定 K3=10000，种子0，每组10次更新、每次256步，在更新0、5、10分别评估。每次评估都包含无掩码诊断 `diagnostic` 和有掩码交付 `delivery`，每条路径均为一次贪心与四次采样，最终交付统一独立验收和选优。

`REWARD_INITIAL_CHECKPOINT` 必须指向未做阶段二更新的 `stage2_initial.pt`。程序检查更新/采样计数为0、优化器为空、实例签名一致，使用该文件中的固定基准任务，不重新构造或收紧基准。每组重新载入同一网络和优化器状态，重新设置相同采样种子；训练保持软奖励且不启用推理覆盖。K3 同时进入观察，因此本轮强制等于初始模型的10000，不做缩放实验。

每实例的共同失败惩罚取四组所需下界的最大值，在四组间保持相同，并写入日志。η=1 会重新训练作为受控对照，不能直接套用历史失败惩罚较小的 η=1 结果。比较主结果取第10次更新，不恢复中途最好 checkpoint；完整奖励随 η 改变，不用于跨组排名。

结果写入 `save/b_fjsp_reward_experiments/<时间戳>/`：

- `run_config.json`、`fixed_baselines.json`：实验参数、精确固定基准与共同失败惩罚。
- `eta_*/updates.jsonl`、`episodes.jsonl`：真实训练诊断、η、K3、超额量和奖励分项。
- `eta_*/stage2_latest.pt`：该组最后一次更新的模型和完整配置，原初始文件不覆盖。
- `eta_*/diagnostic/`、`eta_*/delivery/`：逐评估点 CSV、选优来源、最后一轮精确排程和甘特图。
- `eta_*/comparison/`：相对 η=1 的同路径逐案例差异。
- `evaluation_summary.jsonl`、`summary.json`、`report.md`：物理完整率、F1合格轨迹率、超额程度和最终交付对比。
- `curves/reward_comparison.png`、`gantt/index.html`：四组诊断曲线与八个分支的甘特图导航。

此模式只读取 `data_b_fjsp/train`，不使用 test 选参数。7个demo上的单种子10次更新只用于机制诊断；有效性要结合更多训练和独立验证集确认，不能据此宣布泛化提升。

## 组批算子与候选预算

拌胶批次按同品名和设备容量检查，批内固有前置时间取成员最大值；烧结仍保留原工艺前置一致口径。加载校验、候选分组、解码与独立校验采用相同业务规则。

`run_b_fjsp_experiment.py` 顶部的 `CANDIDATE_CONFIG` 控制候选策略。保留旧策略 `single`（单成员）、`ready`（就绪排序）、`weight_desc`、`weight_asc` 和 `subset`，并新增以下基础业务算子。普通 API 的 `BatchOperatorConfig()` 仍默认旧策略，避免历史 checkpoint 缺字段时悄悄增加候选；统一入口显式启用旧策略与基础算子的组合。每兼容组每策略由 `per_operator_budget` 限额，之后按设备、动作类型和总候选预算轮转裁剪。同一动作稳定去重并合并 `sources`，来源不进入动作 ID，也不增加 HGNN 输入维度。

普通候选全被掩码屏蔽时，恢复被裁剪的工序种子、设备组合与单成员方案，再调用同一解码器试排。保底有独立的 `fallback_max_previews`（默认 512），实际试排总数最多为普通总预算加保底预算；它允许返回候选超过普通 `max_candidates`。设为 0 可关闭保底，`max_expansions=0` 也会关闭本轮所有扩展。保底仍是有限启发式搜索，失败只表示未找到可继续动作，不证明实例全局无解。

`episodes.jsonl` 和评估 CSV 的 `candidate_diagnostics` 记录完整回合候选生成次数、试排量、保底次数，以及各策略的生成、裁剪、去重、试排失败、提交命中和耗时。CSV 中该字段是 JSON 文本；多个来源的命中计数允许重叠，试排耗时在共享来源之间平分。候选构造、试排和总耗时分别记录，总耗时还包含去重及统计等开销。`f1_violation_reward` 单列终局超额惩罚，并绘入奖励曲线。

候选配置随 checkpoint 保存。旧 checkpoint 未声明独立保底预算时恢复为 0；旧模型可以加载，但会使用当前业务规则和候选实现，不代表对历史候选序列的逐步复现。

最终交付在以下候选中按 F1、F2 字典序选优：

- 模型贪心方案。
- K 次模型采样产生的完整可行方案。
- 保留基准方案。
- 对上述每份完整可行方案分别执行就绪优先烧结重排的结果。

每份候选重新经过独立校验，阶段二还检查 F1 上限。烧结重排失败或更差时，原方案仍参与选优。选优只保证本次候选集中的最优性，不保证全局最优。

## 基础组批算子与对照

| 算子 | 当前行为 |
| --- | --- |
| B01 整单优先 | 装不下的整单先跳过，继续寻找能完整装入的工序，减少不必要切尾 |
| B02 必要拆分 | 剩余量超过该工序全部可选设备的最大容量时，只生成当前设备上的一个子批 |
| B03 固定就绪窗口 | 按种子左端点及多个 W 构造候选，保证整批就绪跨度≤W |
| B05 补满 | 同时保留整单基础批与补满批，按完整试排计算等待和运输阶梯 |
| B09 容量分层 | 每台设备按自身容量及60%、80%、100%软装载目标构造整单组合；目标装不下时保留整单或满容量子批，不为凑比例切碎工序 |
| B11 时长增量最小 | 动态优先加入使批加工时长增加最少的成员；速率按实际投入量计时，固定单批时长不随拆量线性缩短 |
| B12 工序完结优先 | 优先清已部分分配工序的尾量，保留大小整单组合；后继按分配完成和已知流转时刻释放 |

`ready_windows_min=(720,1440,2160)` 使用分钟，B03按这些窗口生成候选，B11采用其中最大跨度限制；`target_load_percent=(60,80,100)` 控制B09。窗口、目标装载率均是启发式参数，其他策略仍可生成不同组合。B04、B06—B08及B10留待后续实现。

算子使用同一数量上下文，不修改正式剩余量或预占后续设备。生成后先合并来源、去重与裁剪，再由现有解码器生成掩码；常规工序、球磨喷雾联排及最终硬约束未改变。小候选预算可能裁掉部分算子代表，诊断会记录遗漏量，不承诺每种算子在任意预算下都能保留。

在现有入口设置 `MODE="compare_operators"`，用 `OPERATOR_CHECKPOINT` 指定一个阶段二模型。程序冻结参数，沿用该模型保存的7个demo基准，对比 `legacy` 与 `operators` 两个分支；候选预算、推理保护、评估种子和每条策略轨迹数保持一致。还会分别运行最早释放、F1增量和装载率三种规则，帮助区分候选机制与冻结模型的偏好。

输出到 `save/b_fjsp_operator_experiments/<时间戳>/`：

- `report.md`：F1/F2字典序结果、批次数、拆分工序数、各算子来源及真实试排耗时。
- `comparison/`：规则与模型各方法的逐案例差异。
- `legacy/`、`operators/`：原始评估、`schedule_metrics.jsonl`、精确交付、来源和甘特图。
- `fixed_baselines.json`：两分支共享的基准任务。
- `gantt/index.html`：两分支交互甘特图总入口。

相同预算指相同上限，不代表实际动作步数或试排总量相同。算子来源计数允许重叠；冻结模型对照的局部收益不能解释成新模型训练收益。普通泛化模式会显式使用统一入口的当前候选配置，并在输出配置中记录覆盖；直接调用泛化 API 而不传覆盖时仍沿用 checkpoint 配置。

## 运行结果

每次训练创建独立目录 `save/b_fjsp_experiments/<时间戳>/`。

| 路径 | 内容 |
| --- | --- |
| `seed_*/updates.jsonl` | PPO 更新、损失及优化器诊断 |
| `seed_*/episodes.jsonl` | 完整或失败回合、奖励和结束原因 |
| `seed_*/evaluations.csv` | 各方法的逐案例评估与指标 |
| `seed_*/evaluation_trials.csv` | 每条原始策略轨迹，保留失败原因 |
| `seed_*/selection_audit.jsonl` | 四类候选的接受、拒绝及最终来源 |
| `seed_*/final_schedules/stage2/` | 最后一轮精确交付及其指标、来源 |
| `seed_*/*.pt` | 初始、最后一轮及验证选中的模型 |
| `curves/` | 学习曲线、规则对照和失败统计 |
| `gantt/index.html` | 自动生成的甘特图总入口 |

双击 `gantt/index.html` 可在本机浏览器中筛选案例、查看工单流转、缩放时间轴并点击任务查看阶段和批次成员。每个案例还提供 PNG、任务 CSV、成员 CSV 和排程 JSON。多种子运行会显示种子选择页。

新实验的甘特图直接读取同轮保存的精确交付，重新验收并核对日志指标与来源。界面区分 PPO 贪心、PPO 采样、保留基准及烧结重排的父来源。PPO 自身的成功率与最终组合交付率分别记录。

## 比较两轮结果

在 PyCharm 中直接运行 `b_fjsp/learning/result_comparison.py`，设置底部的 `OLD_DIRECTORY`、`NEW_DIRECTORY`。比较器支持实验总目录或单个种子目录，取各方法最后一次评估结果，并在新目录的 `comparison/` 下输出：

- `report.md`：中文汇总和逐案例差异。
- `differences.csv`：精确目标差值、改善百分比、耗时及来源变化。

比较器只读取已有结果，不加载模型或启动训练。失败目标保持空值；预算、种子和目标上限差异会单独提示。代码版本使用 Git 管理。

## 项目结构

| 路径 | 用途 |
| --- | --- |
| `b_fjsp/` | 输入加载、约束解码、候选生成、业务环境、校验与图表 |
| `b_fjsp/encoding/` | HGNN 图编码和候选动作编码 |
| `b_fjsp/learning/` | Actor-Critic、PPO、评估、最终选优和结果比较 |
| `data_b_fjsp/train/` | 原有 7 个训练 demo、参考排程及字段说明 |
| `data_b_fjsp/test/` | 10 个参数、规模和未知类别合成留出实例 |
| `tests/` | 当前业务系统的自动测试 |
| `run_b_fjsp_experiment.py` | 日常训练及自动输出的统一入口 |
| `train_b_fjsp_ppo.py` | 底层训练入口和主流程复用的实例加载函数 |
| `export_b_fjsp_gantt.py` | 按需补导出历史运行的甘特图 |
| `validate_b_fjsp_*.py` | 开发验证工具，部分函数也供自动测试复用 |
| `方案/`、业务技术方案及研究说明 | 业务规则与设计资料 |

实例字段和原 7 个案例规则见 [训练数据说明](data_b_fjsp/train/README.md)，数据划分见 [数据集说明](data_b_fjsp/README.md)，留出构造和评估口径见 [测试数据说明](data_b_fjsp/test/README.md)。当前留出集由业务模板扰动和扩展得到，可以检查受控泛化表现，不能替代真实车间数据的外部验证。

## 开发验证

当前环境使用 Python 3.13、PyTorch 2.12，绘图使用 Matplotlib。测试框架使用 Python 标准库 unittest；旧版 Gym 环境和 `.fjs` 数据流程已经移除。

在项目根目录执行全部自动测试：

```bash
.venv/bin/python -m unittest discover -s tests -q
```

也可在 PyCharm 中将 `tests` 目录作为 unittest 目标运行。测试涵盖输入、解码、独立验收、掩码、环境、图编码、PPO、保存恢复、统一选优、结果对比及甘特图导出。集成测试只进行少量更新。

## 来源与许可

项目最初基于论文 *Flexible Job Shop Scheduling via Graph Neural Network and Deep Reinforcement Learning* 的 FJSP 实现进行业务化开发。原论文作者为 Wen Song、Xinyang Chen、Qiqiang Li、Zhiguang Cao，DOI：10.1109/TII.2022.3189725。原有许可证见 [LICENSE](LICENSE)。
