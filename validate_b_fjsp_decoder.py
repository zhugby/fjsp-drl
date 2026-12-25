"""在 PyCharm 中直接运行，回放业务 FJSP 的参考排程。"""
from pathlib import Path
import unittest

from b_fjsp.replay import replay_case

# 可改为某个案例子目录。
INPUT_PATH = Path(__file__).resolve().parent / "data_b_fjsp" / "train"
# 同时运行日历、解码器及输入校验测试，可改为 False 只回放参考排程。
RUN_TESTS = True


def main():
    """回放选定案例，汇总两层指标，并按开关执行全部业务模块测试。"""
    root = Path(INPUT_PATH)
    folders = [root] if (root / "instance.json").is_file() else sorted(
        path.parent for path in root.glob("*/instance.json"))
    if not folders:
        raise ValueError(f"未找到案例目录 {root}")
    # 单个案例失败时继续检查其余案例，最后统一以异常标记整体验证失败。
    passed, failed = 0, []
    for folder in folders:
        try:
            results = replay_case(folder)
            passed += len(results)
            print(f"\n{folder.name} 通过")
            for name, result in results.items():
                print(f"  {name}  F1={result['f1']}  F2={result['f2']}")
        except (AssertionError, ValueError) as error:
            failed.append(folder.name)
            print(f"\n{folder.name} 失败：{error}")
    print(f"\n回放完成，通过 {passed} 个参考场景，失败 {len(failed)} 个案例。")
    if failed:
        raise AssertionError(f"回放失败 {failed}")
    # 回放负责业务参考一致性，测试还覆盖非法动作、版本冲突与跨班边界。
    if RUN_TESTS:
        tests = Path(__file__).resolve().parent / "tests"
        suite = unittest.defaultTestLoader.discover(str(tests), pattern="test_b_fjsp_*.py")
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful():
            raise AssertionError("边界或错误输入测试失败")


if __name__ == "__main__":
    main()
