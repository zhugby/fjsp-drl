"""在 PyCharm 中直接运行，复现指定训练结果并导出 7 个案例的甘特图。"""
from pathlib import Path

from b_fjsp.gantt import export_gantt
from train_b_fjsp_ppo import load_instances

PROJECT_DIR = Path(__file__).resolve().parent
RUN_DIRECTORY = PROJECT_DIR / "save/b_fjsp_experiments/20261225_095529_007429"
INPUT_PATH = PROJECT_DIR / "data_b_fjsp" / "train"
# latest 对应最后一次更新，stage2.pt 对应验证选中的最佳模型。
CHECKPOINT_NAME = "stage2_latest.pt"


def main():
    """所有任务通过独立校验和同轮指标核对后生成本地离线页面。"""
    output = export_gantt(RUN_DIRECTORY, load_instances(INPUT_PATH), checkpoint_name=CHECKPOINT_NAME)
    print(f"甘特图已生成 {output / 'index.html'}")
    print("双击 HTML 可在浏览器中切换案例、筛选工单、缩放和查看任务详情。")
    print("每个案例另有 gantt.png、tasks.csv、members.csv、schedule.json。")


if __name__ == "__main__":
    main()
