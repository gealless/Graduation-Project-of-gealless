"""Rebuild the paired service and response figure from the archived table."""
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
    data = pd.read_csv(root/'paired.csv')
    plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,axes = plt.subplots(1,2,figsize=(8,3.6),layout='constrained',sharey=True)
    colors = {'local':'#646c74','joint':'#b16030','mpc':'#625283','ppo':'#00738b'}
    markers = {'local':('o',38),'joint':('s',115),'mpc':('D',75),'ppo':('o',28)}
    for ax,(window,rows) in zip(axes,data.groupby('window')):
        for method in ('local','joint','mpc','ppo'):
            group = rows[rows.method.eq(method)]
            worst = group[['delta_inference_rate','delta_batch_rate']].min(axis=1)
            marker,size = markers[method]
            ax.scatter(100*worst,group.response_shortfall_kwh*1000,
                       edgecolors=colors[method],facecolors='none',marker=marker,
                       label=method.upper(),s=size,linewidths=1.3)
        ax.axvline(-2,color='.35',lw=.8,ls='--')
        ax.set_title(f'{rows.response_minutes.iloc[0]} min | {rows.arrivals.iloc[0]} arrivals')
        ax.set_xlabel('Worst class change vs local (pp)')
    axes[0].set_ylabel('Response shortfall (Wh)')
    axes[1].legend(frameon=False)
    for extension in ('png','pdf','svg'):
        fig.savefig(root/f'heldout_service.{extension}',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    main()
