import json
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from b_fjsp import check_instance, load_instance, InstanceValidationError
from b_fjsp.check_instance import main
from contextlib import redirect_stdout
from io import StringIO

ROOT = Path(__file__).resolve().parents[1] / "data_b_fjsp"


class InputTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "instance.json"
        self.data = json.loads((ROOT / "01_regular/instance.json").read_text())

    def save(self):
        self.path.write_text(json.dumps(self.data), encoding="utf-8")
        return self.path

    def assert_error(self, code, table=None, field=None):
        report = check_instance(self.save())
        self.assertFalse(report.valid)
        matches = [i for i in report.issues if i.code == code]
        self.assertTrue(matches, report.to_dict())
        if table:
            self.assertEqual(matches[0].table, table)
        if field:
            self.assertEqual(matches[0].field, field)
        with self.assertRaises(InstanceValidationError) as caught:
            load_instance(self.path)
        self.assertFalse(caught.exception.report.valid)
        return matches[0]

    def test_all_demos_load_and_index(self):
        paths = sorted(ROOT.glob("*/instance.json"))
        self.assertEqual(len(paths), 7)
        for path in paths:
            with self.subTest(path=path):
                instance = load_instance(path)
                raw = json.loads(path.read_text())
                self.assertEqual(len(instance.operations_by_id), len(raw["operations"]))
                self.assertEqual(len(instance.pending_operation_ids),
                                 len(raw["operations"]) - len(raw["operation_initial_states"]))
                for route in instance.operations_by_job.values():
                    for left,right in zip(route,route[1:]):
                        self.assertEqual(instance.predecessor_by_operation[right.operation_id], left.operation_id)
                for op in instance.operations_by_id.values():
                    self.assertEqual(op.required_qty_units * instance.config.weight_step_kg, op.required_qty_kg)
                with self.assertRaises(TypeError):
                    instance.jobs_by_id["new"] = None

    def test_decimal_precision(self):
        self.data["instance_config"][0]["weight_step_kg"] = 0.1
        obj = load_instance(self.save())
        self.assertEqual(obj.operations_by_id["J01-Z0548"].required_qty_units, 2000)
        self.assertEqual(obj.config.weight_step_kg, Decimal("0.1"))

    def test_missing_and_unknown_fields(self):
        del self.data["jobs"][0]["product_name"]
        self.data["operations"][0]["typo"] = 1
        self.assert_error("MISSING_FIELD", "jobs", "product_name")
        self.assertIn("UNKNOWN_FIELD", [i.code for i in check_instance(self.path).issues])

    def test_duplicate_id(self):
        self.data["jobs"].append(self.data["jobs"][0].copy())
        self.assert_error("DUPLICATE_KEY", "jobs", "job_id")

    def test_bad_reference_has_location(self):
        self.data["operation_machine_options"][0]["machine_id"] = "missing"
        issue = self.assert_error("UNKNOWN_MACHINE", "operation_machine_options", "machine_id")
        self.assertEqual(issue.row_index, 0)
        self.assertEqual(issue.entity_ids["machine_id"], "missing")

    def test_boolean_is_not_number(self):
        self.data["operations"][0]["required_qty_kg"] = True
        self.assert_error("INVALID_TYPE", "operations", "required_qty_kg")

    def test_invalid_seq_type(self):
        self.data["operations"][0]["seq_no"] = 1.0
        self.assert_error("INVALID_TYPE", "operations", "seq_no")

    def test_invalid_route(self):
        self.data["operations"][0]["seq_no"] = 2
        self.assert_error("INVALID_ROUTE")

    def test_weight_not_divisible(self):
        self.data["instance_config"][0]["weight_step_kg"] = 3
        self.assert_error("WEIGHT_PRECISION")

    def test_bad_calendar(self):
        self.data["machine_calendars"].append(self.data["machine_calendars"][0].copy())
        self.assert_error("OVERLAPPING_WINDOWS")

    def test_unsorted_calendar_is_sorted(self):
        row = self.data["machine_calendars"][0]
        row["end_min"] = 100
        self.data["machine_calendars"].insert(0, dict(machine_id=row["machine_id"], start_min=100, end_min=20000))
        obj = load_instance(self.save())
        self.assertEqual(obj.calendars_by_machine[row["machine_id"]][0].start_min, 0)

    def test_processing_mode_exclusive(self):
        self.data["operation_machine_options"][0]["rate_kg_per_hour"] = 100
        self.assert_error("INVALID_PROCESSING_FIELDS")

    def test_missing_capacity(self):
        del self.data["machines"][-1]["batch_capacity_kg"]
        self.assert_error("MISSING_CAPACITY")

    def test_missing_candidate(self):
        self.data["operation_machine_options"] = [
            r for r in self.data["operation_machine_options"] if r["operation_id"] != "J02-Z0588"]
        self.assert_error("MISSING_OPTION")

    def test_initial_state_prefix(self):
        del self.data["operation_initial_states"][0]
        self.assert_error("INVALID_INITIAL_PREFIX")

    def test_wip_time_conflict(self):
        self.data = json.loads((ROOT / "06_in_progress/instance.json").read_text())
        self.data["operation_initial_states"][0]["production_end_min"] = 1800
        self.assert_error("INITIAL_TIME_CONFLICT")

    def test_unknown_wash_history_warning(self):
        report = check_instance(ROOT / "03_zero_wait_calendar/instance.json")
        self.assertTrue(report.valid)
        self.assertEqual(report.warning_count, 2)

    def test_insufficient_calendar(self):
        for row in self.data["machine_calendars"]:
            row["end_min"] = 1
        self.assert_error("INSUFFICIENT_CALENDAR")

    def test_zero_denominator(self):
        self.data["instance_config"][0]["objective"]["k1"] = 0
        self.assert_error("NON_POSITIVE")

    def test_invalid_timezone(self):
        self.data["instance_config"][0]["timezone"] = "missing/zone"
        self.assert_error("INVALID_DATETIME")

    def test_malformed_files(self):
        for content in ('{"jobs":[],"jobs":[]}', '{"x":NaN}', '{"x":Infinity}', '{', '[]'):
            with self.subTest(content=content):
                self.path.write_text(content)
                self.assertFalse(check_instance(self.path).valid)

    def test_missing_file(self):
        self.assertFalse(check_instance(self.path).valid)

    def test_cli_exit_codes_and_json(self):
        with redirect_stdout(StringIO()) as output:
            code = main([str(ROOT), "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(len(json.loads(output.getvalue())), 7)
        self.data["jobs"][0]["route_code"] = "bad"
        self.save()
        with redirect_stdout(StringIO()):
            self.assertEqual(main([str(self.path)]), 1)


if __name__ == "__main__":
    unittest.main()
