"""Read authenticated annual archives; fitting and outcome scoring are separate processes."""
import io,hashlib,zipfile,json,sys,os,platform
from functools import lru_cache
from pathlib import Path
from collections import Counter
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sklearn,scipy
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc,brier_score_loss
from sklearn.model_selection import StratifiedKFold,GroupKFold
from sklearn.linear_model import LogisticRegression
from core import *

HERE=Path(__file__).resolve().parent
D=Path(os.environ.get('CMS_DATA',str(HERE/'raw')))
OUT=HERE/'inputs'
A='2021-01-27'; B='2022-05-27'; Y1='2022-04-27';Y2='2023-08-30'; LATE='2023-12-21'
ARMS=['F','Local','N1','U','C','M0']
INFO={}
def dump(p,data):
    p.write_text(json.dumps(data,indent=2,ensure_ascii=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x),allow_nan=False),encoding='utf-8')
def read(p):
    return pd.read_csv(p,dtype={'ccn':str},float_precision='round_trip')
def save(df,path):
    pd.DataFrame(df).to_csv(path,encoding='utf-8-sig',index=False)
def sha(p):
    with p.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def annual(yr):
    return D/f'nursing-homes_annual_{yr}.zip'
@lru_cache(maxsize=1)
def month(date):
    with zipfile.ZipFile(annual(date[:4])) as a:
        name=f'nursing-homes_{date}.zip'
        data=a.read(name)
        info=json.loads(a.read('manifest.json'))
        assert {k['filename']:int(k['filesize']) for src in info for k in src['resources']}[name]==len(data)
        INFO[date]={'monthly_sha256':hashlib.sha256(data).hexdigest()}
        return zipfile.ZipFile(io.BytesIO(data))
ID='Federal Provider Number'
def csv(data,cols):
    try: data.decode('utf-8-sig'); enc='utf-8-sig'
    except UnicodeDecodeError: enc='cp1252'
    t=pd.read_csv(io.BytesIO(data),encoding=enc,dtype=str,usecols=lambda s:s in cols+[ID,CC,'Processing Date'],low_memory=False)
    t=t.rename(columns={CC:'ccn',ID:'ccn','Provider State':'State'})
    t.ccn=t.ccn.str.strip().str.upper()
    assert t.ccn.str.fullmatch('[0-9A-Z]{6}').fillna(False).all()
    return t
def frame(date,k,cols):
    z=month(date)
    files=[x for x in z.namelist() if Path(x).name.startswith('NH_'+k+'_') and x.endswith('.csv')]
    assert len(files)==1
    data=z.read(files[0])
    t=csv(data,cols)
    proc=pd.to_datetime(t['Processing Date'])
    assert proc.notna().all() and proc.max()<=pd.Timestamp(date)
    INFO[date][k]=dict(file=files[0],sha256=hashlib.sha256(data).hexdigest(),rows=len(t),processed=str(proc.max().date()))
    return t
def roster(date):
    r=frame(date,'ProviderInfo',FIELDS+['Provider State',HISTUSD])
    m=frame(date,'QualityMsr_MDS',['Measure Code','Resident type','Measure Period','Measure Description','Four Quarter Average Score'])
    m=m[m['Measure Code'].eq('401')&m['Resident type'].eq('Long Stay')]
    assert m['Measure Description'].eq('Percentage of long-stay residents whose need for help with daily activities has increased').all()
    assert set(r.ccn)==set(m.ccn) and r.ccn.is_unique and m.ccn.is_unique
    periods=m['Measure Period'].unique().tolist()
    assert periods==(['2019Q3-2020Q2'] if date==A else ['2021Q1-2021Q4'])
    INFO[date]['ADL_period']=periods
    d=r[['ccn']+FIELDS+[HISTUSD]].merge(m[['ccn','Four Quarter Average Score']],on='ccn',validate='1:1',how='left').rename(columns={'Four Quarter Average Score':'adl'})
    for k in VARS+[HISTUSD]:
        INFO[date].setdefault('dot_missing',{})[k]=int(d[k].eq('.').sum())
        d[k]=pd.to_numeric(d[k].replace('.',np.nan),errors='raise').astype(float)
        assert np.isfinite(d[k].dropna()).all() and d[k].dropna().ge(0).all()
    assert d.adl.dropna().le(100).all() and d.State.notna().all()
    d['log_prior_fines']=np.log1p(d[HISTUSD])
    return d
PC=['Penalty Type','Penalty Date','Fine Amount']
def fines(t):
    t=t[t['Penalty Type'].eq('Fine')].copy()
    c=pd.to_numeric(t['Fine Amount'])*100
    assert c.notna().all() and c.ge(0).all() and np.max(abs(c-c.round()))<.00001
    t['cents']=c.round().astype('int64')
    t['day']=pd.to_datetime(t['Penalty Date'])
    assert t.day.notna().all()
    return t[['ccn','day','cents']]
def records(date,ids,origin=None):
    t=fines(frame(date,'Penalties',PC))
    assert t.day.max()<=pd.Timestamp(date)
    rng=dict(start=str(t.day.min().date()),end=str(t.day.max().date()))
    if origin:
        first=pd.Timestamp(origin)+pd.Timedelta(days=1)
        last=pd.Timestamp(origin)+pd.Timedelta(days=270)
        assert t.day.min()<first and t.day.max()>=last
        t=t[t.day.between(first,last)]
        rng.update(window_start=str(first.date()),window_end=str(last.date()),days=270)
    x=t[t.ccn.isin(ids)].copy()
    rng.update(records=len(t),matched=len(x),ccns=x.ccn.nunique(),repeat_keys=x.duplicated().sum(),first=str(x.day.min().date()),last=str(x.day.max().date()))
    if origin:
        rng['by_30days']=x.groupby((x.day-first).dt.days//30).size().tolist()
        assert len(rng['by_30days'])==9
    INFO[date]['Fine']=rng
    return x
def total(ids,x):
    return ids.map(x.groupby('ccn').cents.sum()).fillna(0).astype('int64')/100
def save_stats(d,name):
    desc=d.select_dtypes('number').describe().T
    desc['missing']=d.isna().sum()
    save(desc.reset_index(),OUT/(name+'_stats.csv'))
    for k in CATS:
        save(d[k].value_counts(dropna=False).reset_index(),OUT/(name+'_'+k.replace(' ','_')+'.csv'))
