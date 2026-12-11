"""Plot paired service trade-offs from the congestion validation replay."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    run=parser.parse_args().run
    data=pd.read_csv(run/'congestion_summary.csv')
    plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(8,3.4),layout='constrained')
    for ax,batch in zip(axes,(False,True)):
        modes=([('queue','No reserve','#006c85'),('reserve_1','Reserve 1 slot','#ac532a'),
                ('calendar_1','Reserve + admission check','#5c577c')]
               if 'calendar_1' in set(data['mode']) else
               [('queue','No reserve','#006c85'),('reserve_1','Reserve 1 slot','#ac532a'),
                ('reserve_2','Reserve 2 slots','#5c577c')]
               if 'reserve_1' in set(data['mode']) else
               [('neither','Immediate admission','#006c85'),('delay_only','Batch queue','#ac532a')])
        for mode,label,color in modes:
            rows=data[data.batch.eq(batch)&data['mode'].eq(mode)]
            ax.plot(rows.gpu_per_site,rows.on_time_pct,'o-',label=label,color=color)
        ax.set(xlabel='GPU slots per site',ylabel='On-time arrivals (%)',xticks=[2,3,4])
        ax.set_title('Batch' if batch else 'Inference',loc='left')
    axes[0].legend(fontsize=8)
    fig.suptitle('Validation days 14–17 | fixed arrivals and routing score')
    for ext in ('png','svg','pdf'):
        fig.savefig(run/f'congestion.{ext}',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    main()
