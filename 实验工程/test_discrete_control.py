import unittest
from src.discrete_control import simulate, plan


class DiscreteControlTest(unittest.TestCase):
    def test_nonpreemptive_execution_and_restoration(self):
        jobs=[dict(id='a',slots=2,duration=23,release=0,deadline=30),
              dict(id='b',slots=1,duration=30,release=0,deadline=90)]
        rows,starts,completed=simulate(jobs)
        self.assertEqual(completed,2)
        self.assertEqual(len(rows),120)
        for job in jobs:
            self.assertLessEqual(starts[job['id']]+job['duration'],job['deadline'])
        for row in rows:
            self.assertLessEqual(row['active_gpu'],2)
            self.assertAlmostEqual(row['grid_kw'],row['it_kw']+row['cooling_kw']+
                                   row['charge_kw']-row['discharge_kw'])
            self.assertLessEqual(row['temperature_c'],27+1e-6)
            self.assertGreaterEqual(row['soc_kwh'],.4-1e-6)
            self.assertAlmostEqual(row['charge_kw']*row['discharge_kw'],0)
        self.assertAlmostEqual(rows[-1]['soc_kwh'],1.2)
        self.assertLessEqual(rows[-1]['temperature_c'],25.5+1e-6)

    def test_impossible_nonpreemptive_task_returns_failure(self):
        solution,diagnostic=plan(0,20,24,1.2,
            [dict(id='a',slots=2,duration=15,release=0,deadline=10)],{},1.2)
        self.assertIsNone(solution)
        self.assertNotEqual(diagnostic['solver_status'],0)


if __name__=='__main__':
    unittest.main()
