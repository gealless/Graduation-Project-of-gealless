import unittest

import numpy as np

from queue_control_pilot import experiment
from src.flexibility import Task
from src.queue_control import QueueControl, TEMP_LIMIT, solve


class QueueControlTest(unittest.TestCase):
    def test_zero_export_limits_forecast_and_realized_discharge(self):
        load = np.full(5,.14)
        plan, _, _ = solve(load,np.ones(5),np.ones(5,dtype=bool),
                           24.,1.2,29.,0.,1.2,False,no_export=True)
        self.assertIsNotNone(plan)
        self.assertTrue(np.all(load+plan[0]+plan[1]-plan[2]>=-1e-9))
        controller = QueueControl(0,300,'local',(2,),24.,1.2,no_export=True,
                                  response_minutes=5,recovery_minutes=0)
        controller.actions = [(0.,0.,.5,0,0.,'test')]
        controller.observe(60)
        self.assertAlmostEqual(controller.logs[0]['grid_kw'],0.)
        self.assertAlmostEqual(controller.soc[0],1.2-.14/(.94*60))

    def test_same_gpu_capacity_different_thermal_and_storage_state(self):
        load = np.full(30,.64)
        cap = np.full(30,.65)
        responding = np.ones(30,dtype=bool)
        cool, _, _ = solve(load,cap,responding,24.,1.2,29.,0.,1.2,False,
                           time_limit=2.,hard_cap=True)
        warm, _, _ = solve(load,cap,responding,26.9,.4,29.,0.,1.2,False,
                           time_limit=2.,hard_cap=True)
        self.assertIsNotNone(cool)
        self.assertIsNone(warm)

    def test_feedback_filters_candidate_on_committed_minute(self):
        controller = QueueControl(0,600,'joint',(2,2,2),27.,.4,
                                  response_minutes=3,recovery_minutes=5,
                                  estimate_duration=lambda task,parts:30)
        controller.actions = [(0.,0.,0.,0,0.,'fixed')]*3
        inference = Task(10,30,1,1,False,'req')
        candidate = ((),0,1,1,30.)
        self.assertFalse(controller.allow_start(inference,10,candidate,([],[],[])))
        self.assertEqual(controller.candidates[-1]['reason'],'committed_minute')

    def test_forced_timeout_preserves_the_event_clock_and_soc(self):
        tasks = [Task(590,130,1,1,False,'request')]
        records, _, trace, control = experiment(tasks, ({},{False:(100.,130.)}),
                                                0,'fixed_reserve','nominal',True)
        self.assertEqual(records.iloc[0].finish_s,720)
        fallback = trace[trace.source.eq('fallback') & trace.time_s.eq(600) & trace.site.eq(0)]
        self.assertEqual(len(fallback),1)
        self.assertEqual(fallback.iloc[0].solver_status,1)
        self.assertEqual(len(trace),900)
        self.assertLessEqual(trace.temperature_c.max(),TEMP_LIMIT+1e-6)
        self.assertIsNotNone(control.terminal)


if __name__=='__main__':
    unittest.main()
