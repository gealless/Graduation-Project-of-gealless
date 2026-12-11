import unittest

from src.flexibility import Task, power_and_accounting, replay, deadline_calendar


class FlexibilityTest(unittest.TestCase):
    def test_deadline_calendar_competes_for_future_capacity(self):
        busy=[(0,2,50)]
        self.assertTrue(deadline_calendar((2,),0,busy,[('a',2,20,70)],0)[0])
        self.assertFalse(deadline_calendar((2,),0,busy,
                                          [('a',2,20,70),('b',2,20,75)],0)[0])
        self.assertFalse(deadline_calendar((2,),1,[],[('a',2,20,70)],0)[0])

    def test_infeasible_admission_is_rejected_before_acceptance(self):
        tasks=[Task(0,20,2,1,True,'a')]
        rows,_=replay(tasks,({}, {True:(20,20)}),0,120,True,False,60,.55,2,
                      (2,2,2),1,True)
        self.assertEqual(rows.iloc[0].status,'rejected')
        self.assertTrue(rows.iloc[0].admission_rejected)
        self.assertIsNone(rows.iloc[0].accept_s)

    def test_reserve_preserves_inference_but_expires_oversized_batch(self):
        tasks=[Task(0,20,2,1,True,'batch'),Task(1,10,1,1,False,'infer')]
        rows,_=replay(tasks,({}, {True:(20,20),False:(10,10)}),
                      0,120,True,False,60,.55,2,(2,2,2),1)
        rows=rows.set_index('task_id')
        self.assertEqual(rows.loc['batch','status'],'expired')
        self.assertGreater(rows.loc['batch','reserve_blocked_events'],0)
        self.assertEqual(rows.loc['infer','status'],'on_time')

    def test_release_priority_expiry_and_exact_deadline(self):
        tasks = [Task(0, 60, 2, 1, True, f'b{i}') for i in range(6)]
        tasks += [Task(1, 20, 1, 1, True, 'expired'),
                  Task(60, 90, 1, 1, False, 'inference')]
        rows, snapshots = replay(tasks, ({}, {True:(60,60),False:(90,90)}),
                                 0,180,True,False,59,0,0)
        rows = rows.set_index('task_id')
        self.assertEqual(rows.loc['expired','status'],'expired')
        self.assertEqual(rows.loc['inference','start_s'],60)
        self.assertEqual(rows.loc['inference','status'],'on_time')
        self.assertEqual(len(snapshots),6)

    def test_wait_retry_and_cross_day_energy(self):
        tasks = [Task(86350, 50, 2, 1, True, f'b{i}') for i in range(6)]
        tasks += [Task(86399, 2, 1, 1, True, 'waiting')]
        rows, _ = replay(tasks, ({}, {True:(50,50)}), 85500, 87300,
                         True,False,60,0,0)
        rows, power = power_and_accounting(rows,85500,87300)
        row = rows.set_index('task_id').loc['waiting']
        self.assertEqual((row.accept_s,row.start_s,row.finish_s),(86399,86400,86402))
        self.assertAlmostEqual(power.loc[power.minute_start_s.eq(86400),
                                         'batch_increment_kw'].sum(),.25*2/60)

    def test_split_cannot_see_observed_duration(self):
        est = ({}, {False:(65,110)})
        for observed in (30,100):
            rows, _ = replay([Task(59,observed,1,2,False,'x')],est,0,180,False,True,
                             1800,.55,2)
            rows,power = power_and_accounting(rows,0,180)
            self.assertEqual(rows.iloc[0].parts,2)
            self.assertEqual(rows.iloc[0].gpu_slots,2)
            self.assertGreater(power.loc[power.minute_start_s.eq(60),'gpu_increment_kw'].sum(),0)


if __name__ == '__main__':
    unittest.main()
