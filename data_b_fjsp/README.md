# 业务排程数据集

- `train/`：原有 7 个 demo，保留原始 `instance.json`、`expected.json` 和案例编号。移动目录不改变实例内容，因此已有 checkpoint 仍可用于恢复。
- `test/`：10 个未参与训练的合成留出实例，使用不同业务参数，另含 12/18 工单和未知物料类别的扩展。

训练入口、开发验证和原有回归测试默认读取 `train/`。对数据集根目录调用 `load_instances` 时也只选择 `train/`，不会递归合并 `test/`。`check_b_fjsp_data.py` 可以检查两个分区的输入格式。

在根目录 `run_b_fjsp_experiment.py` 中，`MODE="train"` 训练，`MODE="evaluate"` 只评估 `TEST_PATH` 下的新实例。目前默认是 evaluate，模型路径由 `EVALUATION_CHECKPOINT` 指定。评估沿用 checkpoint 的词表和缩放，不执行参数更新。

字段和原有 7 个案例说明见 [train/README.md](train/README.md)，留出集构造及评估口径见 [test/README.md](test/README.md)。
