"""Verify locked inputs and efficacy denominators before fitting or resampling."""
from pathlib import Path
import hashlib,json,sys,os
from core import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
I=P/'inputs'
T=P/'tables'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(f):return pd.read_csv(f,dtype={'ccn':str},float_precision='round_trip')
def js(f):return json.loads(f.read_text(encoding="utf8"))
def store(d,f): f.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")
def save(d,f):pd.DataFrame(d).to_csv(f,encoding="utf-8-sig",index=False)
if __name__=='__main__':
    T.mkdir(exist_ok=True)
    lock=js(I/'lock.json')
    for f,h in lock['files'].items():
        if (I/f).is_file(): assert sha(I/f)==h,f
    assert sha(P/'core.py')==lock['scripts']['core.py']
    assert sha(I/'lock.json')==js(I/'verified.json')['lock']
    dev=read(I/'dev.csv.gz'); ev=read(I/'eval_features.csv.gz'); lab=read(I/'endpoints.csv.gz')
    assert ev.ccn.equals(lab.ccn) and 'future' not in ev
    assert (len(dev),len(ev))==(15340,15197)
    assert dev.ccn.is_unique and ev.ccn.is_unique
    assert not dev.State.isna().any() and not ev.State.isna().any()
    rows=[]
    fig,ax=plt.subplots(2,3,figsize=(10,5.4),layout='constrained')
    for (label,d,days,color) in [('Development',dev,'2021-01-27','#155879'),('Evaluation',ev,'2022-05-27','#ac4e17')]:
        events=read(I/('dev_events.csv.gz' if d is dev else 'eval_events.csv.gz'))
        assert (pd.to_datetime(events.day)-pd.Timestamp(days)).dt.days.between(1,270).all()
        assert set(events.ccn)<=set(d.ccn)
        amt=d.ccn.map(events.groupby('ccn').cents.sum()).fillna(0).astype('int64')/100
        assert np.array_equal(amt,dev.future if d is dev else lab.future)
        assert np.allclose(d.log_prior_fines,np.log1p(d[HISTUSD]),equal_nan=True)
        for j,(c,title) in enumerate(zip([*VARS,'log_prior_fines','future','state_count'],['Nurse hours per resident-day','ADL decline (%)','Cycle 1 deficiencies','log(1 + prior fines)','log(1 + follow-up fines)','Facilities per jurisdiction'])):
            x=amt if c=='future' else d.State.value_counts() if c=='state_count' else d[c]
            z=x.dropna(); q1,q3=z.quantile([.25,.75]); iqr=q3-q1
            count=int((~z.between(q1-1.5*iqr,q3+1.5*iqr)).sum())
            assert np.isfinite(z).all() and z.min()>=0
            rows.append(dict(cohort=label,variable=c,n=len(z),missing=int(x.isna().sum()),mean=z.mean(),sd=z.std(),median=z.median(),min=z.min(),max=z.max(),iqr_flags=count))
            a=ax.flat[j]
            a.hist(np.log1p(z) if c=='future' else z,bins=30,density=True,histtype='step',lw=1.4,color=color,label=label)
            a.set_title(title,fontsize=11);a.spines[['top','right']].set_visible(False)
    ax[0,0].legend(frameon=False,fontsize=9)
    for a in ax[:,0]:a.set_ylabel('Density')
    fig.savefig(T/'input_check.png',dpi=160)
    save(rows,T/'diagnostics.csv')
    store({f.relative_to(P).as_posix():sha(f) for f in sorted(I.rglob('*')) if f.is_file()},T/'source_hashes.json')
    print('IDs, 270-day events, amounts and locked inputs verified; no exclusions.')
    print(pd.DataFrame(rows).to_string(index=False))
