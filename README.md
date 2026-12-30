# HGNN-PPO 业务柔性作业车间排程系统

本项目使用业务实例 JSON、确定性约束解码、候选动作掩码、HGNN 图编码和 PPO 策略完成车间排程。当前覆盖常规工序、球磨喷雾联排、拌胶和烧结批处理，提供独立排程校验、训练日志、结果对比与交互甘特图。

## 日常使用

在 PyCharm 中选择项目现有 Python 环境，直接运行根目录的 `run_b_fjsp_experiment.py`。文件顶部 `MODE="train"` 执行训练，`MODE="evaluate"` 只评估新实例。目前默认 evaluate，避免检查泛化时重新训练。训练参数仍为种子 0、两个阶段各 50 次更新、每次 256 步、每 5 次评估一次。

训练模式只读取 `data_b_fjsp/train/`，自动完成两阶段训练、规则和模型对照、最终排程选优、模型保存、学习曲线与甘特图导出。开发验证脚本无需在每次训练前手动运行。

评估模式由 `EVALUATION_CHECKPOINT` 指定阶段二模型，`TEST_PATH` 指向 `data_b_fjsp/test/`。它使用训练时的词表和缩放，在 10 个未见的合成实例上运行贪心、采样和规则对照，不更新模型或拟合测试词表。报告和甘特图输出到 `save/b_fjsp_generalization/<时间戳>/`。PPO 自身成功率与规则兜底后的完整交付率分开展示。新实例 F1 上限由独立固定规则生成，不复用训练实例的上限或测试证明排程。

两种模式结束时都会在控制台打印算法耗时、图表导出耗时以及本次调用总耗时（秒和分钟）。训练算法耗时包含两阶段训练、评估、选优和模型/日志保存；泛化算法耗时包含模型加载、规则基准、推理、选优和验收。总耗时还包含数据加载与报告、图表输出，泛化的分项耗时也保存到 `summary.json`。

训练算法耗时会在训练返回后立即刷新到控制台，早于曲线和甘特图导出；各阶段结束也会打印本阶段耗时。直接使用 `train_b_fjsp_ppo.py` 时同样打印阶段一、阶段二及完整调用耗时。历史运行的训练耗时可查看 `seed_*/run_status.json` 中的 `elapsed_seconds`。

需要一次运行完成训练和泛化时，设置 `MODE="train_evaluate"`。程序先训练并导出训练甘特图，再用本次每个种子的 `POST_TRAIN_CHECKPOINT`（默认 `stage2_latest.pt`）评估 test。该模式不使用手动配置的历史 `EVALUATION_CHECKPOINT`，也不根据测试结果挑选模型。泛化输出位于本次训练目录的 `generalization/seed_*/`，控制台分别打印训练、逐种子泛化及整体耗时。

阶段一优化换洗目标 F1；阶段二在冻结的 F1 上限下优化加权生产完工和 F2，并启用目标掩码及按实例计算的失败惩罚。

最终交付在以下候选中按 F1、F2 字典序选优：

- 模型贪心方案。
- K 次模型采样产生的完整可行方案。
- 保留基准方案。
- 对上述每份完整可行方案分别执行就绪优先烧结重排的结果。

每份候选重新经过独立校验，阶段二还检查 F1 上限。烧结重排失败或更差时，原方案仍参与选优。选优只保证本次候选集中的最优性，不保证全局最优。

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
