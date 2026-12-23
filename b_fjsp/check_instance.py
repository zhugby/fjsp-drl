"""使用 python -m b_fjsp.check_instance PATH 检查文件或目录。"""
import argparse
import json
from pathlib import Path

from .loader import check_instance


def main(argv=None):
    """解析检查路径，汇总诊断，并以退出码表示是否存在输入错误。"""
    parser = argparse.ArgumentParser(description="检查业务 FJSP instance.json 输入")
    parser.add_argument("path", type=Path)
    parser.add_argument("--json", action="store_true", help="输出 JSON 诊断")
    args = parser.parse_args(argv)
    paths = sorted(args.path.rglob("instance.json")) if args.path.is_dir() else [args.path]
    if not paths:
        parser.error("目录中没有 instance.json")
    results = [(path, check_instance(path)) for path in paths]
    if args.json:
        print(json.dumps([dict(path=str(p), **r.to_dict()) for p,r in results], ensure_ascii=False, indent=2))
    else:
        for path,report in results:
            print(f"{path} {'通过' if report.valid else '失败'}，错误 {report.error_count}，警告 {report.warning_count}")
            for issue in report.issues:
                print(f"  {issue.severity} {issue.code} {issue.table}[{issue.row_index}].{issue.field} {issue.message}")
    return int(any(not report.valid for _,report in results))


if __name__ == "__main__":
    raise SystemExit(main())
