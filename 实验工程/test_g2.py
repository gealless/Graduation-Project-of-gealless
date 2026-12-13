from itertools import product
from time import perf_counter
import unittest

import numpy as np

from src.flexibility import Task
from src.g2_planner import Job, Start, State, check, fixed_plan, joint_mpc, options, repair
from src.g2_replay import replay


def state(capacity=(1,), temperature=24., soc=1.2, cap=.85):
    return State(0, capacity, np.full(len(capacity),temperature), np.full(len(capacity),soc),
                 (), np.zeros(len(capacity)), None, np.full(6,cap),
                 np.array([True,True,False,False,False,False]), margin=0., restore=False)


class G2Test(unittest.TestCase):
    def test_enumeration_and_deadline_conflict(self):
        s = state()
        candidate = Job("new",1,60,61)
        for due, expected in ((180,2),(61,1)):
            jobs = [Job("existing",1,60,due,True),candidate]
            exact = []
            for starts in product(options(jobs[0],s),[None,*options(candidate,s)]):
                result = fixed_plan(s,jobs,[x for x in starts if x],perf_counter()+2)
                if result is not None:
                    exact.append(result.objective)
            timing = dict(build_s=0.,solve_s=0.,check_s=0.,phase_begin=perf_counter())
            model = joint_mpc(s,jobs,perf_counter()+5,timing)
            self.assertIsNotNone(model)
            self.assertTrue(check(s,jobs,model))
            self.assertEqual(len(model.starts),expected)
            self.assertAlmostEqual(model.objective[1],min(exact)[1],places=6)
            heuristic = repair(s,jobs,(),perf_counter()+5)
            self.assertEqual(len(heuristic.starts),expected)

    def test_same_slots_different_thermal_storage_state(self):
        job = Job("job",2,120,120,True)
        chosen = [Start("job",0,2,0,120)]
        cold = state((2,),cap=.56)
        hot = state((2,),temperature=27.,soc=.4,cap=.56)
        self.assertIsNotNone(fixed_plan(cold,[job],chosen,perf_counter()+2))
        self.assertIsNone(fixed_plan(hot,[job],chosen,perf_counter()+2))

    def test_short_sighted_response_leaves_recovery_debt(self):
        s = state((2,),cap=.40)
        job = Job("job",2,120,120,True)
        chosen = [Start("job",0,2,0,120)]
        result = fixed_plan(s,[job],chosen,perf_counter()+2)
        self.assertIsNotNone(result)
        self.assertGreater(result.actions[0,2,:2].sum(),0.)
        s.restore = True
        self.assertFalse(check(s,[job],result))

    def test_exact_deadline_and_causal_history(self):
        estimates = ({},{False:(30.,50.),True:(30.,50.)})
        for observed in (90.,110.):
            tasks = [Task(5,observed,1,1,False,"first"),Task(70,4,1,1,False,"later")]
            rows, controls, decisions, _ = replay(tasks,estimates,"plan_repair",duration=1,
                observation=6,recovery=4,capacity=(1,),restore=False)
            self.assertEqual(rows[0]["start_s"],5)
            self.assertEqual(rows[0]["finish_s"],5+observed)
            self.assertEqual(len(controls),6)
            self.assertTrue(all(r["grid_kw"] >= -1e-7 for r in controls))
            history = [(d["time_s"],d["starts"],d["actions"]) for d in decisions if d["time_s"] <= 70]
            if observed == 90.:
                previous = history
            else:
                self.assertEqual(previous,history)

    def test_timeout_blocks_new_commitment(self):
        tasks = [Task(5,12,1,1,False,"first")]
        rows,_,decisions,_ = replay(tasks,({},{False:(12.,12.)}), "joint_mpc",
                                    duration=1,observation=4,recovery=2,capacity=(1,),force_timeout=0)
        self.assertIsNone(rows[0]["accept_s"])
        self.assertTrue(decisions[0]["fallback"])


if __name__ == "__main__":
    unittest.main()
