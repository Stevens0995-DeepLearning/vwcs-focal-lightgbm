from source import *
import time
from sklearn.metrics import log_loss
SEED=42
def train(a,b,folder,n,mode):
    folder.mkdir(parents=True,exist_ok=False)
    fixed=mode=='fixed'
    geo=mode=='geo'
    feat=FIELDS+['adl',HISTUSD,'log_prior_fines']
    x=a[feat].copy()
    z=b[feat].copy()
    cutoff=ARCH if fixed else round(float(a.prior.quantile(.95)),6)
    y=a.future.gt(cutoff).astype(int).values
    assert y.sum()>=9
    folds=GroupKFold(3).split(x,y,x.State) if geo else StratifiedKFold(3,shuffle=True,random_state=42).split(x,y)
    prep=[]; cv=[];scores={}; foldid=np.full(len(y),-1)
    for i,(ii,jj) in enumerate(folds):
        trans=Pipeline([('features',Transform(n))])
        xt=trans.fit_transform(x.iloc[ii]); xv=trans.transform(x.iloc[jj])
        tr=trans[0]
        prep.append((xt,xv,tr.index(x.iloc[ii]),tr.pct_['P75'],ii,jj))
        foldid[jj]=i
    def evaluate(arm,alpha,gamma,rounds):
        for j,(xt,xv,v,c,ii,jj) in enumerate(prep):
            s,model,_=fit(xt,xv,y[ii],v,c,arm,alpha,gamma,max(rounds),SEED)
            for k in rounds:
                vraw=s if k==max(rounds) else model.predict(xv,num_iteration=k,raw_score=True,num_threads=1)
                scores.setdefault((arm,alpha,gamma,k),np.full(len(y),np.nan))[jj]=vraw
                cv.append(dict(arm=arm,alpha=alpha,gamma=gamma,trees=k,fold=j,AP=ap(y[jj],vraw)))
    rounds=[300] if fixed else [100,300]
    evaluate('M0',0,0,rounds)
    for alpha,gamma in ([(.90,.25)] if fixed else [(.75,.25),(.75,1.),(.90,.25),(.90,1.)]):
        evaluate('F',alpha,gamma,rounds)
    def best(arm):
        tab=pd.DataFrame(cv)
        t=tab[tab.arm==arm].groupby(['alpha','gamma','trees']).AP.mean()
        return min(t.index,key=lambda s:(-t[s],s[2],s[0],s[1]))
    p0=best('M0'); pf=best('F')
    for arm in ARMS:
        if arm not in ['M0','F']:evaluate(arm,pf[0],pf[1],[pf[2]])
    save(cv,folder/'cv.csv')
    pre=Pipeline([('features',Transform(n))])
    xt=pre.fit_transform(x); xv=pre.transform(z); tr=pre[0]
    v=tr.index(x); vv=tr.index(z)
    cut=tr.pct_['P75']
    wts=pd.DataFrame(dict(ccn=a.ccn,state=a.State,V=v,y=y,fold=foldid))
    result=pd.DataFrame(dict(ccn=b.ccn,state=b.State,V=vv,high=vv>=cut,cutoff=cutoff))
    cfg=dict(scenario=mode,features=tr.cols_,p75=cut,levels={c:list(tr.levels_[c]) for c in CATS},threshold=cutoff,
             n=len(y),positives=y.sum(),eval_n=len(b),same_ccn=len(set(a.ccn)&set(b.ccn)),same_states=len(set(a.State)&set(b.State)),arms={})
    if geo:assert not cfg['same_ccn'] and not cfg['same_states']
    np.savez_compressed(folder/'ranks.npz',hours=tr.pools_[HOURS],adl=tr.pools_['adl'],deficiencies=tr.pools_[DEFS])
    for arm in ARMS:
        par=p0 if arm=='M0' else pf
        oof=scores[(arm,*par)]
        assert np.isfinite(oof).all()
        cal=LogisticRegression(C=1.,max_iter=1000,random_state=SEED).fit(oof[:,None],y)
        raw,model,w=fit(xt,xv,y,v,cut,arm,*par,SEED)
        file=folder/f'{arm}.txt'
        model.save_model(str(file))
        score=lgb.Booster(model_file=str(file)).predict(xv,raw_score=True,num_threads=1)
        assert np.array_equal(raw,score) and np.isfinite(raw).all()
        wts['w_'+arm]=w
        wts['oof_'+arm]=oof
        result['s_'+arm]=raw
        result['p_'+arm]=cal.predict_proba(raw[:,None])[:,1]
        cfg['arms'][arm]=dict(alpha_gamma_trees=par,trees=model.num_trees(),slope=cal.coef_[0,0],intercept=cal.intercept_[0],
                positive_mass=w[y==1].sum(),negative_mass=w[y==0].sum(),unique=len(set(raw)),reload_abs_error=abs(raw-score).max())
    for aa,bb in [('U','C'),('N1','F'),('Local','F')]:
        assert np.isclose(wts.loc[y==1,'w_'+aa].sum(),wts.loc[y==1,'w_'+bb].sum())
    dump(folder/'fit.json',cfg)
    save(wts,folder/'weights_oof.csv.gz')
    save(result,folder/'locked.csv.gz')
    print(folder.name,'M0',p0,'F',pf,'threshold',cutoff,'n+',sum(y),flush=True)

def prepare_data():
    assert pd.Timestamp(A)+pd.Timedelta(days=270)<pd.Timestamp(Y1)<pd.Timestamp(B)
    assert pd.Timestamp(B)+pd.Timedelta(days=270)<pd.Timestamp(Y2)
    a=roster(A)
    a['prior']=total(a.ccn,records(A,a.ccn))
    ev=records(Y1,a.ccn,A)
    a['future']=total(a.ccn,ev)
    b=roster(B)
    OUT.mkdir(parents=True,exist_ok=False)
    save_stats(a,'development');save_stats(b,'evaluation')
    save(a,OUT/'dev.csv.gz');save(b,OUT/'eval_features.csv.gz');save(ev,OUT/'dev_events.csv.gz')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(11,3.3),layout='constrained')
    for ax,col,title in zip(axes,VARS,['Nurse hours per resident-day','ADL decline (%)','Cycle 1 deficiencies']):
        for d,tag,color in [(a,'Development','#26537c'),(b,'Evaluation','#a64515')]:
            ax.hist(d[col].dropna(),bins=50,density=True,label=tag,histtype='step',lw=1.5,color=color)
        ax.set_title(title,fontsize=11)
        ax.spines[['right','top']].set_visible(False)
    axes[0].set_ylabel('Density');axes[0].legend(frameon=False)
    fig.savefig(OUT/'features.png',dpi=300)
    plt.close(fig)
    info=dict(sources=INFO,CCNs_overlap=len(set(a.ccn)&set(b.ccn)),parameters=BASE,seed=42,
              versions=dict(python=sys.version,platform=platform.platform(),pandas=pd.__version__,numpy=np.__version__,
                            lightgbm=lgb.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__),
              inputs={annual(y).name:sha(annual(y)) for y in ('2021','2022','2023')},plan_sha256=sha(HERE/'plan.md'))
    dump(OUT/'development.json',info)
    print('cohorts ready',len(a),len(b),flush=True)
def job(tag):
    a=read(OUT/'dev.csv.gz');b=read(OUT/'eval_features.csv.gz')
    assert 'future' not in b
    n=int(tag[-1]); mode=tag[:-1]
    if mode.startswith('geo'):
        j=int(mode[3:])
        _,idx=list(GroupKFold(5).split(b,groups=b.State))[j]
        b=b.iloc[idx].reset_index(drop=True)
        a=a[~a.State.isin(b.State)&~a.ccn.isin(b.ccn)].reset_index(drop=True)
        mode='geo'
    train(a,b,OUT/tag,n,mode)

if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    prepare_data()
    jobs=['main5','main7','fixed5','fixed7']+['geo'+str(i)+str(n) for i in range(5) for n in [5,7]]
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(job,jobs))
    dump(OUT/'lock.json',dict(frozen_at_utc=pd.Timestamp.now(tz='UTC').isoformat(),jobs=jobs,
         scripts={p.name:sha(p) for p in [HERE/x for x in ['source.py','core.py','fit.py','plan.md']]},
         files={p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()}))
    print('All models frozen')
