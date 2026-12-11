import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

def run(root, output, seed):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    sys.path.insert(0,str(root/'upstream/Time-Series-Library'))
    from models.TimeXer import Model
    paths=sorted((root/'data/raw/mit_jobs').glob('*.csv'))
    paths=paths if len(paths)>=12 else [root/'data/raw/mit_smoke.csv']
    length,horizon=32,4
    groups=[]
    for path in paths:
        data=pd.read_csv(path)
        data=data[data.gpu_index==data.gpu_index.iloc[0]].copy()
        data.index=pd.to_datetime(data.timestamp,unit='s',utc=True)
        series=data[['power_draw_W','utilization_gpu_pct']].resample('1s').mean().dropna()
        if len(series)>=160:
            groups.append((path.stem.split('-')[0],series))
    if len(groups)>=12:
        parts=np.array_split(np.arange(len(groups)),[len(groups)*55//100,len(groups)*65//100,len(groups)*80//100])
        datasets=[[groups[i] for i in part] for part in parts]
    else:
        job,series=groups[0]
        parts=np.array_split(np.arange(len(series)),[int(len(series)*p) for p in (.55,.65,.8)])
        datasets=[[(job,series.iloc[part])] for part in parts]
    training=pd.concat([frame for _,frame in datasets[0]])
    scale=float(training.iloc[:,0].std()) or 1.
    center=float(training.iloc[:,0].mean())
    def windows(dataset):
        xs,ys,keys=[],[],[]
        for job,series in dataset:
            values=series.to_numpy(dtype=np.float32)
            values[:,0]=(values[:,0]-center)/scale
            values[:,1]/=100
            for i in range(length,len(series)-horizon+1,horizon):
                if (series.index[i+horizon-1]-series.index[i-length]).total_seconds()!=length+horizon-1:
                    continue
                xs.append(values[i-length:i])
                ys.append(values[i:i+horizon,0])
                keys.append((job,list(series.index[i:i+horizon])))
        return torch.tensor(np.asarray(xs)),torch.tensor(np.asarray(ys)),keys
    train,validation,cal,test=map(windows,datasets)
    quantiles=torch.tensor([.05,.5,.95])
    cfg=SimpleNamespace(task_name='short_term_forecast',features='MS',seq_len=length,pred_len=horizon,
        use_norm=False,patch_len=8,enc_in=2,d_model=16,dropout=0.,factor=1,n_heads=2,d_ff=32,
        activation='gelu',e_layers=1,embed='timeF',freq='s')
    # MS mode predicts the final input column. Reorder power to that position.
    backbone=Model(cfg)
    head=nn.Linear(horizon,horizon*3)
    def predict(x):
        point=backbone(x.flip(-1),None,None,None).squeeze(-1)
        return (x[:,-1:,0,None]+head(point).reshape(-1,horizon,3)).sort(dim=-1).values
    nn.init.zeros_(head.weight)
    with torch.no_grad():
        head.bias.copy_(torch.tensor([-.1,0.,.1]).repeat(horizon))
    optimizer=torch.optim.Adam(list(backbone.parameters())+list(head.parameters()),lr=.002)
    for _ in range(12):
        error=train[1][...,None]-predict(train[0])
        loss=torch.maximum(quantiles*error,(quantiles-1)*error).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    backbone.eval()
    head.eval()
    with torch.no_grad():
        pred=predict(test[0]).numpy()
        prior=predict(cal[0]).numpy()
    scores=list(np.maximum(prior[:,:,0]-cal[1].numpy(),cal[1].numpy()-prior[:,:,2]))
    rows=[]
    previous_job=None
    initial_scores=list(scores)
    for x,y,(job,timestamps),q in zip(*test,pred):
        if job!=previous_job:
            scores=list(initial_scores)
            previous_job=job
        # Forecast windows are non-overlapping and all previous targets are observed.
        bank=np.asarray(scores[-128:])
        rank=min(len(bank)-1,int(np.ceil((len(bank)+1)*.9))-1)
        adjustment=np.maximum(0,np.sort(bank,axis=0)[rank])
        scores.append(np.maximum(q[:,0]-y.numpy(),y.numpy()-q[:,2]))
        for step in range(horizon):
            for method,bounds in [
                ('persistence',np.repeat(float(x[-1,0]),3)),
                ('quantile',q[step]),
                ('calibrated',q[step]+adjustment[step]*np.array([-1,0,1]))]:
                lo,mid,hi=bounds*scale+center
                rows.append((method,job,timestamps[step],step+1,float(y[step])*scale+center,lo,mid,hi))
    frame=pd.DataFrame(rows,columns=['method','job','target_utc','seconds','actual_w','lo_w','median_w','hi_w'])
    frame.to_csv(output/'forecast.csv',index=False)
    pd.DataFrame([(name,job,len(series)) for name,dataset in zip(('train','validation','calibration','test'),datasets) for job,series in dataset],columns=['split','job','samples']).to_csv(output/'forecast_split.csv',index=False)
    torch.save({'backbone':backbone.state_dict(),'head':head.state_dict(),'seed':seed,'center':center,'scale':scale},output/'forecast.pt')
