"""Plot paired service, energy and facility trajectories from queue replay."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    root = parser.parse_args().run
    summary = pd.read_csv(root/'summary.csv')
    output = root/'figures'
    output.mkdir(exist_ok=True)
    plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    methods = ('fixed_reserve','local','joint','no_recovery')
    labels = ('Fixed reserve','Local correction','Joint feedback','No terminal constraints')
    colors = ('#697582','#b76036','#006983','#715189')
    fig,axes = plt.subplots(2,2,figsize=(9,5.5),layout='constrained',sharex=True)
    for method,label,color in zip(methods,labels,colors):
        trace = pd.read_csv(root/f'congested_warm_{method}'/'control.csv')
        data = trace.groupby('time_s').agg(grid=('grid_kw','sum'),it=('it_kw','sum'),
            temperature=('temperature_c','max'),soc=('soc_kwh','min'),cap=('cap_kw','sum'))
        minute = (data.index-data.index.min())/60
        for ax,metric in zip(axes.flat,('grid','it','temperature','soc')):
            ax.plot(minute,data[metric],color=color,lw=1,label=label)
    axes[0,0].step(minute,data.cap,where='post',color='.25',ls='--',lw=.8,label='Total cap')
    axes[1,0].axhline(27,color='.25',ls='--',lw=.8)
    for ax,label in zip(axes.flat,('Grid power (kW)','IT power (kW)',
                                 'Maximum temperature (°C)','Minimum stored energy (kWh)')):
        ax.set(ylabel=label,xlabel='Minutes from response start')
        ax.axvspan(0,30,color='.85',alpha=.4)
        ax.axvline(270,color='.45',ls=':',lw=.8)
    axes[0,1].legend(fontsize=7)
    fig.suptitle('Development replay | congested arrivals, warm start')
    for extension in ('png','svg','pdf'):
        fig.savefig(output/f'queue_response.{extension}',dpi=180)
    plt.close(fig)

    data = summary[summary.method.isin(methods)&~summary.forced_timeout].copy()
    data['on_time_pct'] = 100*data.on_time/data.arrivals
    fig,axes = plt.subplots(1,2,figsize=(8,3.7),layout='constrained')
    for i,(method,label,color) in enumerate(zip(methods,labels,colors)):
        group = data[data.method.eq(method)]
        for ax,metric,unit in [(axes[0],'on_time_pct','On-time arrivals (%)'),
                               (axes[1],'response_shortfall_kwh','Response shortfall (kWh)')]:
            for marker,window in [('o','ordinary'),('s','congested')]:
                rows = group[group.window.eq(window)].sort_values('scenario')
                ax.scatter([i-.15,i,i+.15],rows[metric],marker=marker,color=color,s=25,
                           label=window.title() if i==0 else None)
            ax.set(ylabel=unit,xticks=range(4),xticklabels=['Reserve','Local','Joint','No terminal'])
    axes[1].legend(fontsize=8)
    for extension in ('png','svg','pdf'):
        fig.savefig(output/f'queue_comparison.{extension}',dpi=180)
    plt.close(fig)
    data.to_csv(output/'queue_comparison_data.csv',index=False)
    print(output)


if __name__=='__main__':
    main()
