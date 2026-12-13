"""Turn common-bootstrap draws into effect estimates, in original units."""
from sample import *
def read_draws(tag,unit):
    z=np.load(P/'draws'/f'{tag}_{unit}.npz')
    data={}
    for arm in z.files:
        a=z[arm]; assert a.shape==(R+1,12) and np.isfinite(a).all()
        assert a[0,1]==15197
        data[arm]={(5,'AP'):a[:,0]}
        for j,b in enumerate(BUD):
            h,o=a[:,2+2*j],a[:,3+2*j]
            for m,v in dict(H=h,O=o,TP=h+o,**{'U'+str(l):l*h+o for l in LAM}).items():
                data[arm][(b,m)]=v
    return data

def effect(tag,arm,ref,unit,key,x,y,family=0):
    b,m=key
    d=x-y
    lo,hi=np.quantile(d[1:],[.025,.975])
    aa,bb=(np.quantile(d[1:],[.025/family,1-.025/family]) if family else (np.nan,np.nan))
    return dict(scenario=tag,arm=arm,ref=ref,unit=unit,budget=b,metric=m,delta=d[0],lo=lo,hi=hi,
           estimate=x[0],reference=y[0],R=R,family_size=family,adjusted_lo=aa,adjusted_hi=bb)
def run():
    points=pd.concat([read(P/'draws'/f'{tag}.csv') for tag in old+new],ignore_index=True)
    rows=[];interactions=[];between=[]
    for unit in ('facility','state'):
        d={tag:read_draws(tag,unit) for tag in old+new}
        for tag in d:
            pairs=[('Local','F'),('N1','F'),('Local','N1')]
            if tag in old:pairs.extend([('Local','M0'),('N1','M0'),('F','M0')])
            for arm,ref in pairs:
                for k,x in d[tag][arm].items():
                    fam=5 if tag=='main5' and (arm,ref)==('Local','F') and k[0]==5 and k[1].startswith('U') else 0
                    rows.append(effect(tag,arm,ref,unit,k,x,d[tag][ref][k],fam))
        for a,b in ['BA','DC','CA','DB','DA','EA','BE']:
            for arm in ['F','Local','N1']:
                for k,x in d[a][arm].items():
                    y=d[b][arm][k]
                    between.append(effect(f'{a}-{b}',arm,arm,unit,k,x,y))
                    if arm=='F':continue
                    fam=8 if a+b in ['BA','DC'] and k in [(5,'AP'),(5,'H')] else 0
                    interactions.append(effect(f'{a}-{b}',arm,'F',unit,k,x-d[a]['F'][k],y-d[b]['F'][k],fam))
        # Pure feature entry and pure training-time entry contrasts
        for a,b in [('B','A'),('D','C'),('E','A')]:
            for arm in ['Local','N1']:
                for k,x in d[a]['F'].items():
                    between.append(effect(f'{a}-{b}','F',arm,unit,k,x,d[b][arm][k]))

    contrasts=pd.DataFrame(rows)
    ints=pd.DataFrame(interactions)
    save(points,T/'metrics.csv')
    save(contrasts,T/'contrasts.csv')
    save(ints,T/'interactions.csv')
    save(between,T/'input_contrasts.csv')
    save(points[points.budget.eq(5)],T/'results_5pct.csv')
    save(contrasts[contrasts.family_size.gt(0)],T/'utility_focus.csv')
    save(ints[ints.family_size.gt(0)],T/'interaction_focus.csv')
    subset=contrasts[contrasts.scenario.isin(old) & contrasts.metric.str.startswith('U') & contrasts.ref.eq('F')]
    keys=['scenario','budget','metric','arm','ref']
    out=subset[subset.unit.eq('facility')][keys+['estimate','reference','delta','lo','hi']].merge(
        subset[subset.unit.eq('state')][keys+['lo','hi']],on=keys,validate='1:1',suffixes=('_facility','_state'))
    save(out,T/'utility_by_budget.csv')
    suf=contrasts[(contrasts.budget==5)&(contrasts.ref=='F')&contrasts.scenario.isin(new)&contrasts.metric.isin(['AP','H','O','TP','U2'])]
    save(suf,T/'mechanism_5pct.csv')
    print(points.query('budget==5')[['scenario','arm','AP','H','O','TP','U2']].to_string(index=False))
    print(contrasts.loc[contrasts.family_size>0,['metric','unit','delta','lo','hi','adjusted_lo','adjusted_hi']].to_string(index=False))
    print(ints.loc[ints.family_size>0,['scenario','arm','metric','unit','delta','lo','hi','adjusted_lo','adjusted_hi']].to_string(index=False))
if __name__=='__main__':run()
