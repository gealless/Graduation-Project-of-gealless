"""Audit paired development results against frozen arrivals and physical accounting."""
import argparse
import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd

from run_g2 import load
from src.g1_protocol import METHODS, read_json
from src.flexibility import ACTIVE_INCREMENT_KW, AUX_KW, IDLE_GPU_KW
from src.queue_control import ETA


def verify(package, run):
    events = {e["event_id"]:e for e in read_json(package/"manifest.json")["development"]}
    summary = pd.read_csv(run/"summary.csv")
    pairs = summary[summary.duration.eq(60) & summary.restore & summary.tracking.eq("lag")]
    assert len(summary) == 82 and not summary.duplicated(["event","method","duration","restore","tracking"]).any()
    assert set(zip(pairs.event,pairs.method)) == {(event,method) for event in events for method in METHODS}
    inputs = {key:{task.task_id:task for task in load(package,event)} for key,event in events.items()}
    for row in summary.itertuples():
        suffix = ("" if row.restore else "-no-recovery") + ("" if row.tracking=="lag" else f"-{row.tracking}")
        root = run/f"{row.event}-{row.method}-{row.duration}m{suffix}"
        tasks = pd.read_csv(root/"tasks.csv",keep_default_na=True)
        steps = pd.read_csv(root/"control.csv")
        decisions = pd.read_csv(root/"decisions.csv")
        source = inputs[row.event]
        assert set(tasks.task_id) == source.keys() and tasks.task_id.is_unique
        assert all(abs(source[t.task_id].submit-t.arrival_s)<=1e-7 for t in tasks.itertuples())
        assert len(steps)==1170 and list(zip(steps.minute,steps.site)) == [(m,s) for m in range(390) for s in range(3)]
        executed = {key:(site,begin,slots) for d in decisions.starts for key,site,begin,_,slots in ast.literal_eval(re.sub(r"np\.float64\(([-+0-9.eE]+)\)", r"\1", d))}
        expected_starts = {t.task_id:(t.site,t.start_s,t.slots)
                           for t in tasks.dropna(subset=["start_s"]).itertuples()}
        assert executed.keys() == expected_starts.keys()
        for key, (site, begin, slots) in executed.items():
            want_site, want_begin, want_slots = expected_starts[key]
            assert site == want_site and slots == want_slots and abs(begin-want_begin)<=1e-7
        for site,g in steps.groupby("site"):
            expected = np.full(390,2*IDLE_GPU_KW)
            edges = {}
            for t in tasks[tasks.site.eq(site)].itertuples():
                stop = min(390*60,t.start_s+source[t.task_id].observed_s)
                if pd.notna(t.finish_s):
                    assert abs(t.finish_s-stop)<=1e-7
                edges[t.start_s] = edges.get(t.start_s,0)+t.slots
                edges[stop] = edges.get(stop,0)-t.slots
                for k in range(int(t.start_s//60),min(390,int(np.ceil(stop/60)))):
                    expected[k] += (min(stop,60*(k+1))-max(t.start_s,60*k))/60*(t.slots*ACTIVE_INCREMENT_KW+AUX_KW)
            assert np.max(np.cumsum([0]+[edges[k] for k in sorted(edges)]))<=2
            assert np.allclose(g.it_kw,expected,atol=1e-7,rtol=0)
            assert np.allclose(g.grid_kw,g.it_kw+g.cooling_kw+g.charge_kw-g.discharge_kw,atol=1e-7,rtol=0)
            assert np.allclose(g.soc_kwh,1.2+((ETA*g.charge_kw-g.discharge_kw/ETA)/60).cumsum(),atol=1e-7,rtol=0)
            assert ((g.charge_kw<=1e-7)|(g.discharge_kw<=1e-7)).all()
    return len(summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    print(f"Verified {verify(args.package,args.run)} paired development cases")
