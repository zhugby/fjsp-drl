"""在 PyCharm 中直接运行，检查业务 FJSP 示例输入。"""
from pathlib import Path

from b_fjsp import check_instance


# 检查全部示例。也可改为某个案例目录或具体的 instance.json 路径。
INPUT_PATH = Path(__file__).resolve().parent / "data_b_fjsp"


def main():
    """检查选定文件或目录，在 PyCharm 控制台展示逐项中文诊断。"""
    path = Path(INPUT_PATH)
    # 使用文件自身位置确定默认路径，PyCharm 的工作目录可自由设置。
    paths = sorted(path.rglob("instance.json")) if path.is_dir() else [path]
    if not paths:
        print(f"目录中没有找到 instance.json：{path}")
        return

    passed = 0
    for instance_path in paths:
        report = check_instance(instance_path)
        passed += int(report.valid)
        print(f"\n{instance_path}")
        print(f"{'通过' if report.valid else '失败'}，错误 {report.error_count}，警告 {report.warning_count}")
        for issue in report.issues:
            location = issue.table or "文件"
            if issue.row_index is not None:
                location += f"[{issue.row_index}]"
            if issue.field:
                location += f".{issue.field}"
            severity = "错误" if issue.severity == "error" else "警告"
            print(f"  {severity} {issue.code} {location}：{issue.message}")

    print(f"\n检查完成，共 {len(paths)} 个实例，通过 {passed} 个，失败 {len(paths) - passed} 个。")


if __name__ == "__main__":
    main()
