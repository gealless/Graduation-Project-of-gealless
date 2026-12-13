import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.g1_protocol import exact_series, time_utc, write_csv
from src.g1_workloads import TASK_FIELDS, candidate_windows, pair_events, stratify, task
from verify_g1 import read_tasks


class ProtocolTest(unittest.TestCase):
    def test_time_alignment_rejects_bad_input(self):
        stamp = time_utc("2024-01-01T00:00Z")
        with self.assertRaisesRegex(ValueError, "expected explicit UTC"):
            time_utc("2024-01-01T00:00+08:00")
        for pairs, message in (([(stamp, 1), (stamp, 2)], "duplicate"),
                               ([], "coverage mismatch"),
                               ([(stamp, None)], "missing")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                exact_series(pairs, [stamp], "test")

    def test_window_excludes_right_boundary_and_keeps_arrival_times(self):
        rows = [task(f"x{i}", 20, i, "inference", 1, 1, 2, "proxy") for i in range(400)]
        rows.append(task("boundary", 20, 16200, "inference", 1, 1, 2, "proxy"))
        selected, audit = candidate_windows({20: rows}, "burst", range(20, 21))
        self.assertEqual((audit[0]["eligible_before_sampling"], audit[0]["retained"]), (400, 50))
        self.assertEqual(audit[0]["first_30"], 50)
        events = pair_events(selected, selected, "test")
        self.assertEqual(len(events[0][1]), 100)
        self.assertTrue(all(row["arrival_s"] < 400 for row in events[0][1]))

    def test_insufficient_or_equal_rank_events(self):
        pairs = [({"event_id": f"{i:02d}", "arrivals": 100, "first_30": 10}, []) for i in range(16)]
        with self.assertRaisesRegex(ValueError, "not enough"):
            stratify(pairs[:15])
        result, _ = stratify(pairs[::-1])
        self.assertEqual([meta["stratum"] for meta, _ in result], [1]*4 + [2]*4 + [3]*4 + [4]*4)
        self.assertEqual([meta["event_id"] for meta, _ in result], [f"{i:02d}" for i in range(16)])

    def test_gpu_rounding_and_task_leakage_check(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tasks.csv"
            row = task("batch:1", 44, 1.25, "batch", 1.0001, 1, 30, "source")
            self.assertEqual(row["gpu_slots"], 2)
            write_csv(path, [row, row], TASK_FIELDS)
            with self.assertRaisesRegex(ValueError, "repeated task"):
                read_tasks(path)
            write_csv(path, [{**row, "gpu_slots": 1}], TASK_FIELDS)
            with self.assertRaisesRegex(ValueError, "GPU rounding"):
                read_tasks(path)


if __name__ == "__main__":
    unittest.main()
