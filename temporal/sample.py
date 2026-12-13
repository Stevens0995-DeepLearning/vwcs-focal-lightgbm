"""Paired, fixed-fit bootstrap. Rows of all arm arrays: original, then 5,000 matched draws."""
import os
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from audit import P,I,T,sha,read,js,save,store
from boot import _counts,SEED
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

BUD=(1,3,5,10,15)
LAM=(1,1.5,2,3,5)
R=5000
old=['main5','main7','fixed5','fixed7']
new=list('ABCDE')
def source(tag):
    src=(I if tag in old else P/'training')/tag/'locked.csv.gz'
    d=read(src)
    a=read(I/'main5/locked.csv.gz');e=read(I/'endpoints.csv.gz')
    assert e.ccn.equals(d.ccn) and d.ccn.is_unique and not d.ccn.isna().any()
    assert d[['ccn','state','high']].equals(a[['ccn','state','high']])
    assert np.allclose(d.V,a.V) and d.notna().all().all()
    assert (d.cutoff==(170734.8 if tag.startswith('fixed') else 65474.35)).all()
    d['y']=(e.future>d.cutoff).astype(int)
    assert d.y.sum()==(190 if tag.startswith('fixed') else 666)
    return d

def sampling(tag,unit):
    d=source(tag)
    arms=['F','Local','N1']+(['M0'] if tag in old else [])
    n=len(d)
    y=d.y.to_numpy(int);h=d.high.to_numpy(bool)
    g=None if unit=='facility' else np.unique(d.state,return_inverse=True)[1].ravel()
    idx={};out={};stats=[]
    for arm in arms:
        s=d['s_'+arm].to_numpy(dtype=float)
        p=d['p_'+arm].to_numpy(dtype=float)
        assert np.isfinite(s).all() and ((p>=0)&(p<=1)).all()
        order=np.argsort(-s,kind='stable');pos=np.nonzero(y[order])[0]
        ends=np.searchsorted(-s[order],-s[order[pos]],side='right')-1
        pend=np.searchsorted(pos,ends,side='right')-1
        idx[arm]=order,pos,ends,pend,h[order[pos]]
        out[arm]=np.zeros((R+1,2+2*len(BUD)))
        for b in BUD:
            k=(n*b+99)//100; sel=order[:k]
            H=int((y[sel]*h[sel]).sum());tp=int(y[sel].sum());O=tp-H
            stats.append(dict(scenario=tag,arm=arm,budget=b,K=k,n=n,P=y.sum(),HP=y[h].sum(),cutoff=d.cutoff[0],
                H=H,O=O,TP=tp,FP=k-tp,FN=y.sum()-tp,recall_H=H/y[h].sum(),recall_O=O/y[~h].sum(),
                Precision=tp/k,Recall=tp/y.sum(),F2=5*tp/(4*y.sum()+k),
                AP=average_precision_score(y,s),ROC_AUC=roc_auc_score(y,s),Brier=brier_score_loss(y,p),
                boundary_tie=int(s[order[k-1]]==s[order[k]]),**{'U'+str(l):H*l+O for l in LAM}))
    rng=np.random.default_rng(SEED)
    for i in range(0,R+1,48):
        j=min(R+1,i+48)
        w=_counts(n,j-i-int(i==0),g,rng)
        if not i:w=np.vstack([np.ones(n,np.int32),w])
        size=w.sum(axis=1)
        for arm,(order,pos,ends,pend,hi) in idx.items():
            v=out[arm][i:j]
            cnt=w[:,order[pos]]
            cum=w[:,order].cumsum(axis=1,dtype=np.int32)
            numer=cnt.cumsum(axis=1,dtype=np.int32)
            assert (numer[:,-1]>0).all()
            v[:,0]=np.sum(cnt*numer[:,pend]/np.maximum(cum[:,ends],1),axis=1)/numer[:,-1]
            v[:,1]=size
            for z,b in enumerate(BUD):
                k=(size*b+99)//100
                kept=np.clip(k[:,None]-cum[:,pos]+cnt,0,cnt)
                hh=kept[:,hi].sum(axis=1)
                v[:,2+z*2]=hh
                v[:,3+z*2]=kept.sum(axis=1)-hh
    for row in stats:
        xx=out[row['arm']][0];z=BUD.index(row['budget'])
        assert np.isclose(xx[0],row['AP'],atol=1e-12,rtol=0)
        assert xx[2+z*2]==row['H'] and xx[3+z*2]==row['O']
    block=P/'draws'
    np.savez_compressed(block/(tag+'_'+unit+'.npz'),**out)
    if unit=='facility':save(stats,block/(tag+'.csv'))
    print(tag,unit,'done',flush=True)
def job(pair):sampling(*pair)
if __name__=='__main__':
    (P/'draws').mkdir(exist_ok=True)
    cases={'archived':old,'matched':new,'all':old+new}[sys.argv[1]]
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(job,[(s,m) for s in cases for m in ('facility','state')]))
