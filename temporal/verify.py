"""Independent checks using archived predictions/weights and event rows (not training)."""
from source import *
from score import verify_lock,load_json
from sklearn.metrics import fbeta_score
lock=verify_lock()
dev=read(OUT/'dev.csv.gz'); test=read(OUT/'eval_features.csv.gz')
a=read(OUT/'dev_events.csv.gz');b=read(OUT/'eval_events.csv.gz')
assert set(a.day).isdisjoint(set(b.day))
for day,d in [(A,a),(B,b)]:
    ids=pd.to_datetime(d.day)-pd.Timestamp(day)
    assert ids.dt.days.between(1,270).all()
    assert (ids.dt.days.min()<=2 and ids.dt.days.max()>=268)
assert np.allclose(total(dev.ccn,a),dev.future)
summary=read(OUT/'metrics.csv')
paired=read(OUT/'paired.csv')
def vr(train,test):
    def part(k):
        a=np.sort(train[k].dropna().values)
        z=test[k].fillna(np.median(a))
        return (np.searchsorted(a,z,'left')+np.searchsorted(a,z,'right'))/(len(a)*2)
    return (1-part(HOURS)+part('adl')+part(DEFS))/3
n=0
for t in lock['jobs']:
    folder=OUT/t
    cfg=load_json(folder/'fit.json')
    s=read(folder/'scored.csv.gz')
    w=read(folder/'weights_oof.csv.gz')
    u=dev.set_index('ccn').loc[w.ccn]; v=test.set_index('ccn').loc[s.ccn]
    assert np.allclose(vr(u,v),s.V) and np.allclose(vr(u,u),w.V)
    if t.startswith('geo'):
        assert not set(u.State)&set(v.State) and not set(u.index)&set(v.index)
    assert np.all(s.high==(s.V>=w.V.quantile(.75)))
    threshold=ARCH if t.startswith('fixed') else round(u.prior.quantile(.95),6)
    assert np.all((total(s.ccn,b)>threshold)==s.y) and np.array_equal(u.future>threshold,w.y)
    a0=cfg['arms']['F']['alpha_gamma_trees'][0]
    p=w.y==1
    q=w.V.quantile(.75)
    for arm in ARMS:
        r=w.V
        local=1+(r-q).clip(lower=0)/(1-q)
        factor={'U':1+r,'C':(1+r[p]).mean(),'N1':(1+r)/(1+r[p]).mean(),'Local':local/local[p].mean()}.get(arm,1.)
        expected=1. if arm=='M0' else np.where(p,a0*factor,1-a0)
        assert np.allclose(w['w_'+arm],expected,rtol=1e-10,atol=1e-11)
        raw=s['s_'+arm]
        prm=cfg['arms'][arm]
        assert np.allclose(expit(prm['slope']*raw+prm['intercept']),s['p_'+arm],atol=1e-13)
        assert prm['reload_abs_error']==0
        tab=summary.query('scenario==@t and arm==@arm and budget==5').iloc[0]
        flag=raw.rank(ascending=False,method='first')<=int(np.ceil(len(s)*.05))
        assert tab.TP==s.y[flag].sum() and tab.H==s.y[flag&s.high].sum()
        assert abs(tab.F2-fbeta_score(s.y,flag,beta=2))<1e-12
        assert abs(tab.AP-ap(s.y,raw))<1e-12
        n+=1
for row in paired.itertuples():
    s=summary.query('scenario==@row.scenario and budget==5').set_index('arm')
    assert abs(s.loc[row.arm,row.metric]-s.loc[row.ref,row.metric]-row.delta)<1.e-10
    assert row.valid==5000
audit=load_json(OUT/'event_audit.json')
assert audit['dev_eval_events']['shared_keys']==0
if 'benchmark' in audit:
    assert audit['benchmark']['vs_eval']['shared_keys']==0
print('Optional background audits run:',sorted(k for k in audit if k.startswith(('benchmark','old_snapshot_'))))
dump(OUT/'verified.json',dict(fit_checks=n,paired_checks=len(paired),verified=True,lock=sha(OUT/'lock.json')))
print('OK',n,'fitted models,',len(paired),'paired estimates, required source and lock checks')
