"""Check input lineage, archived comparisons, weighting, model replay and paired statistics."""
from sample import *
from summarize import read_draws
from scipy.special import expit
from train import transformed
from lightgbm import Booster

def validate():
    assert __debug__
    for f,h in {**js(T/'source_hashes.json'),**js(P/'training'/'lock.json')['files']}.items():
        assert sha(P/f)==h,f
    results=read(T/'metrics.csv');c=read(T/'contrasts.csv'); inter=read(T/'interactions.csv')
    assert len(results)==155 and not results.duplicated(['scenario','arm','budget']).any()
    assert len(c)==3198 and len(inter)==1148,(len(c),len(inter))
    d=read(I/'dev.csv.gz'); e=read(I/'eval_features.csv.gz')
    tally=0
    for tag in new:
        pred=source(tag);base=P/'training'/tag
        cfg=js(base/'fit.json')
        wt=read(base/'weights_oof.csv.gz')
        pos=wt.y==1;v=wt.V; q=v.quantile(.75)
        assert np.all(pos==(d.future>65474.35)) and d.ccn.equals(wt.ccn)
        assert np.all((pred.V>=q)==pred.high)
        _,test,tr=transformed(tag,d,e)
        assert list(test)==cfg['features'] and np.array_equal(tr.index(e),pred.V)
        for arm,m in [('F',v*0+1),('Local',1+(v-q).clip(0)/(1-q)),('N1',1+v)]:
            assert np.allclose(wt['w_'+arm],np.where(pos,.9*m/m[pos].mean(),.1),rtol=0,atol=1e-12)
            model=Booster(model_file=str(base/(arm+'.txt')))
            s=model.predict(test,raw_score=True,num_threads=1)
            assert np.array_equal(s,pred['s_'+arm]) and model.num_trees()==100
            meta=cfg['arms'][arm]
            assert np.allclose(expit(meta['intercept']+meta['slope']*s),pred['p_'+arm],atol=1e-13,rtol=0)
            tally+=1
    oi=read(I/'metrics.csv')
    merged=results.merge(oi,on=['scenario','arm','budget'],suffixes=('','_prev'),validate='1:1')
    assert len(merged)==80
    for m in ['AP','K','TP','O','H','FP','Brier','F2','Precision','Recall']:
        assert np.allclose(merged[m],merged[m+'_prev'],rtol=0,atol=1e-12)
    same=c[(c.budget==5)&c.metric.isin(['AP','H','O','TP'])].merge(read(I/'paired.csv'),on=['scenario','arm','ref','metric','unit'],suffixes=('','_prev'),validate='1:1')
    assert len(same)==160,len(same)
    for m in ['lo','hi','delta']:
        assert np.allclose(same[m],same[m+'_prev'],rtol=0,atol=2e-13)

    rows=0
    for tag in old+new:
        d0=source(tag); n=len(d0)
        for u in ['state','facility']:
            sims=read_draws(tag,u)
            # Independent expansion of first paired draw; ties use original order.
            rnd=np.random.default_rng(20261213)
            if u=='state':
                gs,g=np.unique(d0.state,return_inverse=True)
                w=rnd.multinomial(len(gs),np.full(len(gs),1/len(gs)))[g.ravel()]
                ids=np.repeat(np.arange(n),w)
            else:ids=np.sort(rnd.integers(0,n,size=n,dtype=np.int32))
            for arm,x in sims.items():
                dy=d0.iloc[ids].sort_values('s_'+arm,ascending=False,kind='stable')
                assert np.isclose(average_precision_score(dy.y,dy['s_'+arm]),x[(5,'AP')][1],rtol=0,atol=1e-12)
                for b in BUD:
                    h=dy.head(int(np.ceil(len(ids)*b/100)))
                    assert h[h.high].y.sum()==x[b,'H'][1] and h[~h.high].y.sum()==x[b,'O'][1]
                    rows+=1
            if tag=='A':
                other=read_draws('main5',u)
                for a,z in sims.items():
                    assert all(np.array_equal(other[a][m],v) for m,v in z.items())
    assert np.array_equal(c.query("metric=='U1'")[['delta','lo','hi']].values,c.query("metric=='TP'")[['delta','lo','hi']].values)
    for tab in (c,inter):
        assert (tab.lo<=tab.hi).all()
        assert (tab.R==R).all()
        assert np.allclose(tab.delta,tab.estimate-tab.reference,atol=1e-12)
        wide=tab.pivot(index=['scenario','arm','ref','budget','unit'],columns='metric',values='delta')
        for lm in LAM:assert np.allclose(wide.H*lm+wide.O,wide['U'+str(lm)])
    assert rows==310
    diff={(u,t,arm,m):x for t in new for u in ['facility','state'] for arm,v in read_draws(t,u).items() for (b,m),x in v.items() if b==5}
    for r in inter.itertuples():
        left,right=r.scenario.split('-')
        if r.budget!=5:continue
        def value(tag):
            return diff[r.unit,tag,r.arm,r.metric]-diff[r.unit,tag,r.ref,r.metric]
        arr=value(left)-value(right)
        assert np.allclose([r.delta,r.lo,r.hi],[arr[0],*np.quantile(arr[1:],[.025,.975])])
    checks=dict(verified=True,models_reloaded=tally,archived_point_rows=len(merged),archived_paired_rows=len(same),
        bootstrap_queue_checks=rows,scenario_arm_budgets=len(results),contrasts=len(c),interactions=len(inter),
        tied_budget_boundaries=int(results.boundary_tie.sum()),archived_main5_A_all_draws_identical=True)
    print(checks)
    store(checks,T/'verified.json')
if __name__=='__main__':validate()
