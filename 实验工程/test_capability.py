import unittest
import numpy as np
from src.capability import check


class CapabilityTest(unittest.TestCase):
    def test_feasible_baseline_and_candidate_contrast(self):
        cases=[(24.,1.2,[(30.,90)],True),(24.,1.2,[(35.,20)],False),
               (26.5,.5,[(30.,90)],False)]
        for temp,soc,work,expected in cases:
            baseline,_=check(temp,soc,work,candidate=(0.,30))
            result,trace=check(temp,soc,work)
            self.assertTrue(baseline.success)
            self.assertEqual(result.success,expected)
            if trace:
                self.assertAlmostEqual(sum(trace['gpu_work']),75.)
                self.assertLessEqual(max(trace['temperature_c']),27+1e-7)
                self.assertGreaterEqual(min(trace['soc_kwh']),.4-1e-7)
                self.assertGreaterEqual(trace['soc_kwh'][-1],soc-1e-7)
                self.assertTrue(np.all(trace['charge_kw']*trace['discharge_kw']<1e-8))
                self.assertLessEqual(max(trace['grid_kw'][:30]),.65+1e-7)


if __name__=='__main__':
    unittest.main()
