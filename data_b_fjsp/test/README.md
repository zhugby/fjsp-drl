# 合成留出测试实例

这些实例在训练完成后构造，未放入训练或模型选择流程。实例 ID 与 train 分区分离，业务参数也不同于原 demo。数据来自业务模板的参数扰动与规模扩展，用于测试受控的未见实例表现，不能代表真实工厂分布上的泛化能力。

| 实例 | 工单 / 设备数 | 测试内容 |
|---|---|---|
| test01_regular_release | 2 / 4 | 数量、齐套时间及设备加工参数变化 |
| test02_regular_calendar | 2 / 4 | 参数变化及烧结停班窗口 |
| test03_spray_history | 6 / 4 | 喷雾历史累计量、数量及加工参数变化 |
| test04_joint_calendar | 1 / 5 | 零等待联排与原有分段日历下的新参数 |
| test05_mixing_capacity | 3 / 3 | 拌胶容量、需求量及拆合批变化 |
| test06_sinter_capacity | 1 / 1 | 烧结容量与需求量变化 |
| test07_in_progress | 2 / 6 | 期初在制锚点保留，后续参数发生变化 |
| test08_mixed_9jobs | 9 / 12 | 同规模三路线综合参数变化 |
| test09_mixed_12jobs | 12 / 15 | 新增工单及球磨、喷雾、烧结并行设备 |
| test10_mixed_18jobs_ood | 18 / 15 | 更大规模及训练词表未见的物料编码、材质类别 |

固定生成种子为 314159，各案例使用 seed+案例索引。`manifest.json` 记录种子、模板文件摘要、案例规模和业务内容指纹。`b_fjsp.dataset.build_test_instances` 可在新目录中确定性复现数据，禁止覆盖训练目录或已有留出集。排程时域统一扩展为 120000 分钟，为参数扰动与规模扩展保留可行空间。

每个子目录包含：

- `instance.json`：与训练集相同的 8 张业务表。
- `feasible_schedule.json`：仅用于证明实例存在完整可行解，由固定最早释放规则产生，并通过独立校验器验收。它不是最优解或监督标签，也不参与泛化评估的动作选择、F1 上限构造或最终选优。

测试实例没有复用训练集的 expected.json。泛化评估只读取 instance.json，固定使用模型训练时的词表、缩放和参数；未知类别落入已有未知桶，不扩展词表。

## 如何评估

在 PyCharm 中运行根目录 `run_b_fjsp_experiment.py`：

1. 设置 `MODE="evaluate"`（目前默认）。
2. 用 `EVALUATION_CHECKPOINT` 指定已训练的阶段二模型。
3. `TEST_PATH` 默认指向本目录。

新实例没有训练期的 F1 基准，因此评估先独立运行 earliest_release、f1_increment、load_priority 三种固定规则，以其中最佳完整方案建立该实例的 F1 上限。这些搜索的耗时与来源单独记录，不读取可行性证明。随后运行冻结模型的贪心与 K 次采样，仍使用目标掩码，并对完整可行方案执行烧结重排和统一选优。

输出到 `save/b_fjsp_generalization/<时间戳>/`，包含：

- `report.md` / `summary.json`：模型自身完整率、有效采样数和最终交付来源。
- `run_config.json`：模型路径、测试实例编号、固定词表、未知类别统计及新实例基准口径。
- `baseline_results.csv` / `baseline_construction.jsonl`：独立规则基准搜索结果。
- `evaluation_trials.csv` / `evaluations.csv`：逐轨迹和逐方法目标、失败原因、耗时。
- `selection_audit.jsonl` / `final_schedules/stage2/`：最终选择及精确交付。
- `gantt/index.html`：新实例排程与规则兜底来源。

评估器拒绝训练/模型选择出现过的实例 ID、仅改名的训练内容及重复测试内容。它不保存新模型，评估前后还核对参数摘要与词表。最终交付可以来自规则基准，因此应优先看 PPO 贪心完整率和有效采样轨迹比例，再看 F1/F2 及组合交付效果。训练或调参后反复查看本集，会削弱其作为最终独立测试集的意义。
