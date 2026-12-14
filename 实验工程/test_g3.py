import unittest

import numpy as np

from src.flexibility import Task
from src.g2_replay import replay, response_profile


class MultiResponseTest(unittest.TestCase):
    def test_frozen_segments_and_final_recovery_deadline(self):
        mask, caps, cutoff = response_profile(60, .85, 390, 240, [(0, 60), (90, 150)])
        self.assertEqual(cutoff, 390)
        np.testing.assert_array_equal(np.flatnonzero(mask), [*range(60), *range(90, 150)])
        np.testing.assert_array_equal(caps[[59, 60, 89, 90, 149, 150]], [.85, 1.9, 1.9, .85, .85, 1.9])
        with self.assertRaises(ValueError):
            response_profile(60, .85, 390, 240, [(0, 60), (59, 150)])

    def test_replay_settles_two_segments(self):
        tasks = [Task(61, 12, 1, 1, False, "request")]
        _, controls, _, terminal = replay(tasks, ({}, {False: (12., 12.)}), "joint_mpc",
                                         duration=1, segments=[(0, 1), (2, 3)],
                                         observation=6, recovery=2, capacity=(1,))
        self.assertEqual([r["minute"] for r in controls if r["responding"]], [0, 2])
        self.assertAlmostEqual(terminal[1][0], controls[4]["soc_kwh"])
        self.assertTrue(all(r["grid_kw"] >= -1e-7 for r in controls))
