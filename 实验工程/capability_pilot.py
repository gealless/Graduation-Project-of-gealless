"""Run same-capacity, differing-obligation and state counterexamples."""
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter
import pandas as pd
from src.capability import check


def main():
    output=Path(__file__).resolve().parent/'runs'/datetime.now().strftime('%Y%m%d-%H%M%S-capability')
    output.mkdir(parents=True)
    rows=[]
    for name,temp,soc,existing in [
        ('reference',24.,1.2,[(30.,90)]),
        ('tight_deadline',24.,1.2,[(35.,20)]),
        ('warm',26.9,1.2,[(30.,90)]),
        ('low_soc',24.,.4,[(30.,90)]),
        ('warm_low_soc',26.5,.5,[(30.,90)])]:
        begin=perf_counter()
        result,trace=check(temp,soc,existing)
        baseline,_=check(temp,soc,existing,candidate=(0.,30))
        rows.append(dict(scenario=name,initial_temperature_c=temp,initial_soc_kwh=soc,
                         immediate_gpu_capacity=2,candidate_gpu_minutes=45,candidate_deadline=30,
                         obligations=json.dumps(existing),baseline_feasible=baseline.success,
                         feasible=result.success,
                         status=result.message,solve_s=perf_counter()-begin))
        if trace is not None:
            pd.DataFrame(trace).to_csv(output/f'{name}.csv',index=False)
    pd.DataFrame(rows).to_csv(output/'capability_summary.csv',index=False)
    (output/'scope.md').write_text(
        '# 有限窗口能力检查\n\n合成单站、可分工作量 LP，1 分钟步长，30 分钟响应和 90 分钟恢复。'
        'GPU 总容量相同。功率响应限额 0.65 kW，恢复限额 1.5 kW。'
        '热状态与 SOC 是硬约束，终端温度不超过 25.5 °C，SOC 回到初值。'
        '响应阶段仅放电，恢复阶段仅充电。该模型的工作量可分，后续需要离散任务验证。'
        '本实验为机制反例，尚未接入 PPO 或滚动执行。',encoding='utf-8')
    print(output)


if __name__=='__main__':
    main()
