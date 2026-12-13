from source import *
from boot import paired
import json
def load_json(p):return json.loads(p.read_text(encoding='utf8'))
def counter(d):return Counter(zip(d.ccn,pd.to_datetime(d.day),d.cents))
def intersect(a,b):
    return dict(shared_ccns=len(set(a.ccn)&set(b.ccn)),shared_keys=sum((counter(a)&counter(b)).values()),
                shared_facility_dates=len(set(zip(a.ccn,pd.to_datetime(a.day)))&set(zip(b.ccn,pd.to_datetime(b.day)))))
def other(p):
    return fines(csv(p.read_bytes(),PC))
def verify_lock():
    lock=load_json(OUT/'lock.json')
    for path,h in lock['files'].items():assert sha(OUT/path)==h,path
    for path,h in lock['scripts'].items():assert sha(HERE/path)==h
    assert sha(annual('2023'))==load_json(OUT/'development.json')['inputs'][annual('2023').name]
    return lock
def get_labels():
    b=read(OUT/'eval_features.csv.gz')
    dev=read(OUT/'dev_events.csv.gz')
    dev.day=pd.to_datetime(dev.day)
    ev=records(Y2,b.ccn,B)
    ro=frame(Y2,'ProviderInfo',[])
    assert ro.ccn.is_unique
    late=records(LATE,b.ccn,B)
    assert dev.day.max()<ev.day.min()
    info={'dev_eval_events':intersect(dev,ev),'source':INFO,'late_vs_august':intersect(late,ev)}
    assert info['dev_eval_events']['shared_keys']==0
    bench=D/'optional/NH_Penalties_May2026.csv'
    if bench.exists():
        orig=other(bench)
        info['benchmark']=dict(file=bench.name,sha256=sha(bench),start=orig.day.min(),end=orig.day.max(),n=len(orig),
                               vs_dev=intersect(dev,orig),vs_eval=intersect(ev,orig))
        assert ev.day.max()<orig.day.min()
        old=D/'optional'
        for yr in (2024,2025):
            p=old/f'NH_Penalties_May{yr}.csv'
            if p.exists():
                d=other(p)
                info[f'old_snapshot_{yr}']=dict(file=p.name,sha256=sha(p),start=d.day.min(),end=d.day.max(),
                           as_background_only=intersect(ev,d))
    y=b[['ccn']].copy()
    y['future']=total(y.ccn,ev)
    y['late_future']=total(y.ccn,late)
    y['retained']=y.ccn.isin(ro.ccn)
    info.update(roster_n=len(ro),available=y.retained.sum(),not_retained=(~y.retained).sum(),late_changed_amounts=(y.future!=y.late_future).sum())
    save(ev,OUT/'eval_events.csv.gz')
    save(late,OUT/'late_events.csv.gz')
    save(y,OUT/'endpoints.csv.gz')
    dump(OUT/'event_audit.json',info)
    return y

def analyze(d,tag,rows,swap,tables):
    assert d.ccn.is_unique
    y=d.y.to_numpy(int);h=d.high.to_numpy(bool);pos=y==1
    n=len(d);p=int(y.sum());nh=sum(h&pos)
    assert 0<p<n
    for arm in ARMS:
        s=d['s_'+arm].to_numpy()
        prob=d['p_'+arm].to_numpy()
        order=np.argsort(-s,kind='stable')
        rawAP=ap(y,s)
        d['rank_'+arm]=np.argsort(order)+1
        for budget in [1,3,5,10,15]:
            k=(budget*n+99)//100
            keep=np.zeros(n,bool)
            keep[order[:k]]=True
            if arm=='F':tables[budget]=keep
            old=tables[budget]
            tp=int(y[keep].sum());ht=int(y[keep&h].sum())
            fp=k-tp
            rows.append(dict(scenario=tag,arm=arm,budget=budget,n=n,positives=p,high_pos=nh,prevalence=p/n,K=k,H=ht,O=tp-ht,TP=tp,
                     FP=fp,FN=p-tp,TN=n-p-fp,high_FN=nh-ht,high_recall=ht/nh if nh else np.nan,
                     Recall=tp/p,Precision=tp/k,FPR=fp/(n-p),F2=5*tp/(4*p+k),AP=rawAP,ROC_AUC=auc(y,s),Brier=brier_score_loss(y,prob),
                     tie=bool(s[order[k-1]]==s[order[k]]),cutoff=d.cutoff.iloc[0]))
            swap.append(dict(scenario=tag,arm=arm,ref='F',budget=budget,swaps=sum(keep&~old),
                 H_gained=sum(keep&~old&h&pos),H_lost=sum(~keep&old&h&pos),O_gained=sum(keep&~old&~h&pos),O_lost=sum(~keep&old&~h&pos)))
def score():
    lock=verify_lock()
    labels=get_labels()
    rows=[];switches=[];panel=[]
    for tag in lock['jobs']:
        df=read(OUT/tag/'locked.csv.gz')
        assert df.ccn.is_unique and 'y' not in df
        d=df.merge(labels,on='ccn',how='left',validate='1:1',sort=False)
        assert d.notna().all().all()
        d['y']=(d.future>d.cutoff).astype(int)
        analyze(d,tag,rows,switches,{})
        if not tag.startswith('geo'):
            assert np.array_equal(df.ccn,labels.ccn)
            for alt,sub in [('late',d.assign(y=(d.late_future>d.cutoff).astype(int))),('retained',d[d.retained].copy())]:
                analyze(sub,alt+'_'+tag,rows,switches,{})
            print(tag,int(d.y.sum()),'H+',int(sum(d.high&d.y.eq(1))),'late differences',sum(d.y.ne(d.late_future>d.cutoff)),flush=True)
            for arm in ARMS:
                for i,part in d.groupby(pd.qcut(d['p_'+arm],q=10,duplicates='drop'),observed=True):
                    panel.append(dict(scenario=tag,arm=arm,n=len(part),predicted=part['p_'+arm].mean(),observed=part.y.mean()))
        save(d,OUT/tag/'scored.csv.gz')
    tab=pd.DataFrame(rows)
    save(tab,OUT/'metrics.csv')
    save(switches,OUT/'switches.csv')
    save(panel,OUT/'reliability.csv')
    main=tab[(tab.budget==5)&(tab.scenario.isin(['main5','main7','fixed5','fixed7']))]
    save(main,OUT/'primary.csv')
    print(main[['scenario','arm','AP','ROC_AUC','Brier','H','O','TP','F2','tie']].to_string(index=False))
    geo=[]
    for n in [5,7]:
        tags=[f'geo{i}{n}' for i in range(5)]
        s=tab[(tab.budget==5)&tab.scenario.isin(tags)]
        ids=pd.concat([read(OUT/t/'scored.csv.gz').ccn for t in tags])
        assert ids.is_unique and set(ids)==set(labels.ccn)
        for arm,group in s.groupby('arm'):
            geo.append(dict(inputs=n,arm=arm,macro_AP=group.AP.mean(),macro_ROC_AUC=group.ROC_AUC.mean(),
                     **group[['n','positives','high_pos','K','H','O','TP']].sum().to_dict()))
    save(geo,OUT/'geo_summary.csv')
    dump(OUT/'scored.json',dict(lock_sha256=sha(OUT/'lock.json'),evaluated_utc=pd.Timestamp.now(tz='UTC').isoformat()))

def intervals(tag):
    d=read(OUT/tag/'scored.csv.gz')
    res=[]
    for unit in ['facility','state']:
        z=paired(d,unit,5000)
        z['scenario']=tag
        z['family4']=(tag in ['main5','main7']) & z.ref.eq('F') & z.arm.eq('Local' if tag=='main5' else 'N1') & z.metric.isin(['AP','H'])
        res.append(z)
    t=pd.concat(res)
    save(t,OUT/tag/'intervals.csv')
    print(tag,t[t.family4].to_string(index=False),flush=True)
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    score()
    tags=['main5','main7','fixed5','fixed7']
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(intervals,tags))
    save(pd.concat([read(OUT/t/'intervals.csv') for t in tags]),OUT/'paired.csv')
