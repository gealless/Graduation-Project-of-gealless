"""Plot discrete execution and state feedback on the declared synthetic scenario."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    root=parser.parse_args().run
    plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(9,5.5),layout='constrained')
    for method,color in [('open_loop','#006c85'),('rolling','#ac532a'),
                         ('rolling_no_recovery','#5c577c')]:
        data=pd.read_csv(root/f'{method}_2.csv')
        for ax,key in zip(axes.flat,['temperature_c','soc_kwh','grid_kw','active_gpu']):
            ax.plot(data.minute,data[key],color=color,label=method,lw=1)
    for ax,label in zip(axes.flat,['Temperature (°C)','Stored energy (kWh)',
                                   'Grid power (kW)','Active GPU slots']):
        ax.set(xlabel='Minute',ylabel=label)
        ax.axvspan(30,60,color='.8',alpha=.25)
    axes[0,0].axhline(27,color='black',ls='--',lw=.7)
    axes[0,0].legend(fontsize=7)
    fig.suptitle('Discrete tasks | ambient mismatch +2 °C at minutes 30–59')
    for suffix in ('png','pdf','svg'):
        fig.savefig(root/f'closed_loop.{suffix}',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    main()
