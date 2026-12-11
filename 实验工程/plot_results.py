"""Rebuild diagnostic figures from a full or single-module run."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'font.size':9,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'legend.frameon':False})
COLORS=['#006c85','#ac532a','#5c577c']


def export(fig, output, name, panels, caption):
    for index, ax in enumerate(fig.axes):
        ax.set_title(chr(97+index),loc='left',weight='bold')
    for fmt in ('png','svg','pdf'):
        fig.savefig(output/f'{name}.{fmt}',dpi=180)
    plt.close(fig)
    for panel, frame in panels.items():
        frame.to_csv(output/f'{name}_{panel}.csv',index=False)
    (output/f'{name}.md').write_text(caption+'\n',encoding='utf-8')


def forecast(path, output, label):
    f=pd.read_csv(path,dtype={'job':str},parse_dates=['target_utc'])
    f['error']=(f.actual_w-f.median_w).abs()
    f['coverage']=f.actual_w.between(f.lo_w,f.hi_w).astype(float)
    f['width']=f.hi_w-f.lo_w
    f['score']=f.width+20*((f.lo_w-f.actual_w).clip(lower=0)+(f.actual_w-f.hi_w).clip(lower=0))
    f.loc[f.method.eq('persistence'),['coverage','width','score']]=np.nan
    metrics=['coverage','width','score','error']
    by_job=f.groupby(['job','method','seconds'],as_index=False)[metrics].mean()
    pooled=f.groupby(['method','seconds'],as_index=False)[metrics].mean()
    example=f[f.job.eq(f.job.min())&f.seconds.eq(2)].sort_values('target_utc').copy()
    example['elapsed_s']=(example.target_utc-example.target_utc.min()).dt.total_seconds()
    example=example[example.elapsed_s.lt(240)]
    fig, axes=plt.subplots(2,3,figsize=(10,5.6),layout='constrained')
    fig.suptitle(label)
    ax=axes.flat[0]
    methods=('calibrated','quantile','persistence')
    for method, color in zip(methods[:2],COLORS):
        group=example[example.method.eq(method)]
        ax.fill_between(group.elapsed_s,group.lo_w,group.hi_w,color=color,alpha=.25,label=method)
    ax.plot(group.elapsed_s,group.actual_w,color='black',lw=1,label='Measured')
    ax.set(xlabel='Elapsed time (s)',ylabel='GPU power (W)')
    ax.legend(fontsize=7)
    for ax, metric, ylabel in zip(axes.flat[1:],metrics,
                                  ['Coverage','Width (W)','Interval score (W)','MAE (W)']):
        for method,color in zip(methods,COLORS):
            group=pooled[pooled.method.eq(method)].dropna(subset=[metric])
            ax.plot(group.seconds,group[metric],'o-',color=color,label=method)
        ax.set(xlabel='Horizon (s)',ylabel=ylabel,xticks=sorted(f.seconds.unique()))
        if metric=='coverage':
            ax.axhline(.9,color='.45',ls='--',lw=.8)
        if metric=='error':
            ax.legend(fontsize=7)
    paired=by_job[by_job.seconds.eq(2)].pivot(index='job',columns='method',values='coverage')
    ax=axes.flat[5]
    for _,row in paired.iterrows():
        ax.plot([0,1],[row['quantile'],row['calibrated']],'o-',color='.45',alpha=.7)
    ax.axhline(.9,color='.45',ls='--',lw=.8)
    ax.set(xticks=[0,1],xticklabels=['Uncalibrated','Calibrated'],ylabel='2 s coverage by job')
    export(fig,output,'forecast',{'trajectory':example,'pooled':pooled,'by_job':by_job},
           f'# MIT Supercloud 单 GPU 功率预测\n\n{label}。留出作业 {f.job.nunique()} 个。'
           '轨迹取编号最小作业起始 240 秒内的 2 秒预测。步长指标按目标汇总，末图每条线为同一作业配对结果。虚线为 90% 名义覆盖率。')


def dispatch(path, output, label):
    data=pd.read_csv(path)
    data['on_time']=~(data.rejected|data.late)
    counts=data.groupby(['block','method'],as_index=False).agg(tasks=('on_time','size'),
        on_time=('on_time','sum'),rejected=('rejected','sum'),late=('late','sum'),
        kwh=('kwh','sum'),cost=('cost','sum'),carbon_kg=('carbon_kg','sum'))
    totals=counts.groupby('method',as_index=False).sum(numeric_only=True).drop(columns='block')
    fig,axes=plt.subplots(2,2,figsize=(7.2,5.2),layout='constrained')
    fig.suptitle(label)
    ax=axes.flat[0]
    bottom=np.zeros(len(totals))
    for metric,color in zip(('on_time','rejected','late'),COLORS):
        proportion=totals[metric]/totals.tasks*100
        ax.bar(totals.method,proportion,bottom=bottom,color=color,label=metric)
        bottom+=proportion
    ax.set_ylabel('Share of arrivals (%)')
    ax.legend(fontsize=7,loc='upper center',bbox_to_anchor=(.5,-.12),ncol=3)
    for ax,metric,ylabel in zip(axes.flat[1:],('cost','carbon_kg','kwh'),
                               ('Cost (scenario units)','Emissions (kg CO₂)','Energy (kWh)')):
        table=counts.pivot(index='block',columns='method',values=metric)[list(totals.method)]
        for block,row in table.iterrows():
            ax.plot(list(table.columns),row,'o-',lw=1,label=str(block))
        ax.set_ylabel(ylabel)
    axes.flat[1].legend(title='Block',fontsize=7,ncol=2)
    export(fig,output,'dispatch',{'blocks':counts,'totals':totals},
           f'# 多中心任务调度\n\n{label}。{counts.block.nunique()} 个留出场景块，各方法回放同一批到达。'
           '费用、碳排和能耗按场景块配对，采用原型参数。服务比例以全部到达为分母。')


def control(path, output, label):
    data=pd.read_csv(path)
    failures=data.loc[data.status.ne('ok'),['scenario','method','status','solve_s']]
    failures.to_csv(output/'control_failures.csv',index=False)
    good=data[data.status.eq('ok')].sort_values('minute').copy()
    if good.empty:
        return
    good['response_gap']=good.shortfall_kw.where(good.minute.lt(30),0)/60
    good['recovery_power']=good.grid_kw.where(good.minute.ge(30))
    summary=good.groupby(['scenario','method'],as_index=False).agg(
        response_gap=('response_gap','sum'),recovery_peak=('recovery_power','max'),
        final_soc=('soc_kwh','last'),final_temperature=('temperature_c','last'))
    case=good[good.scenario.eq('nominal')]
    fig,axes=plt.subplots(2,3,figsize=(10,5.4),layout='constrained')
    fig.suptitle(label)
    order=['restore_energy_only','restore_and_limit_peak','without_terminal_recovery']
    names=['Terminal recovery','Recovery + peak limit','No terminal recovery']
    for ax,key,ylabel in zip(axes.flat,('grid_kw','temperature_c','soc_kwh'),
                              ('Grid power (kW)','Temperature (°C)','Stored energy (kWh)')):
        for method,name,color in zip(order,names,COLORS):
            trace=case[case.method.eq(method)]
            ax.plot(trace.minute,trace[key],label=name,color=color,lw=1)
        ax.axvspan(0,30,color='.8',alpha=.3)
        ax.set(xlabel='Elapsed time (min)',ylabel=ylabel)
        if key=='grid_kw' and not case.empty:
            trace=case.drop_duplicates('minute')
            ax.step(trace.minute,trace.cap_kw,where='post',color='black',ls='--',lw=.8,label='Grid cap')
            ax.legend(fontsize=6)
    for ax,key,ylabel in zip(axes.flat[3:],('response_gap','recovery_peak','final_soc'),
                              ('Response shortfall (kWh)','Recovery peak (kW)','Final energy (kWh)')):
        scenarios=list(summary.scenario.unique())
        for index,(method,color,marker) in enumerate(zip(order,COLORS,('o','x','s'))):
            rows=summary[summary.method.eq(method)]
            if not rows.empty:
                ax.scatter([scenarios.index(s)+(index-1)*.12 for s in rows.scenario],
                           rows[key],color=color,marker=marker)
        ax.set(ylabel=ylabel,xticks=range(len(scenarios)),xticklabels=scenarios)
    export(fig,output,'control',{'trajectory':case,'scenarios':summary},
           f'# 算冷储响应和恢复\n\n{label}。合成固定需求开环实例。正常初态轨迹的阴影表示 30 分钟响应，'
           '随后为 240 分钟恢复。两种恢复策略具有相同的终端温度和储能义务。无终端恢复策略用于展示未偿义务。'
           f'失败记录数 {len(failures)}。')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    run=parser.parse_args().run
    metadata=json.loads((run/'run.json').read_text(encoding='utf-8'))
    label=f"{metadata['profile']} | seed {metadata['seed']} | {run.name}"
    output=run/'figures'
    output.mkdir(exist_ok=True)
    inputs={'run.json':hashlib.sha256((run/'run.json').read_bytes()).hexdigest()}
    for name,render in [('forecast',forecast),('dispatch',dispatch),('control',control)]:
        path=run/f'{name}.csv'
        if path.exists():
            render(path,output,label)
            inputs[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    if len(inputs)==1:
        parser.error('the run contains no module result CSV')
    (output/'inputs.json').write_text(json.dumps(inputs,indent=2)+'\n',encoding='utf-8')
    print(output)


if __name__=='__main__':
    main()
