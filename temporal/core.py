"""Local frozen extracts of the project's LightGBM, temporal transform and controlled weights.
The upstream modules are not imported: this run never accesses their original training matrices.
"""
import numpy as np, pandas as pd
import lightgbm as lgb
from scipy.special import expit
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from types import SimpleNamespace

BASE=dict(learning_rate=.025,num_leaves=15,max_depth=5,min_child_samples=30,
          subsample=.85,subsample_freq=1,colsample_bytree=.8,reg_alpha=0.,reg_lambda=1.,
          metric='None',random_state=42,n_jobs=1,verbose=-1)
ARCH=170734.80
CC='CMS Certification Number (CCN)'
HOURS='Reported Total Nurse Staffing Hours per Resident per Day'
DEFS='Rating Cycle 1 Total Number of Health Deficiencies'
HISTUSD='Total Amount of Fines in Dollars'
CATS=['State','Ownership Type','Provider Type']
FIELDS=[*CATS,HOURS,DEFS]
VARS=[HOURS,'adl',DEFS]

def focal_loss_custom(alpha=0.90, gamma=0.50, hessian_mode='bce_proxy'):
    """Stable Focal objective for LightGBM.

    The temporal fits use the focal gradient and the weighted curvature
    defined in fit() below. The alternative hessian_mode is not selected.
    """
    if hessian_mode not in {'bce_proxy', 'focal_weighted'}:
        raise ValueError(f"Unsupported hessian_mode: {hessian_mode}")

    def focal_loss_objective(y_true, y_pred):
        p = expit(y_pred)
        p = np.clip(p, 1e-6, 1 - 1e-6)

        grad_pos = -alpha * (1 - p) ** gamma * (1 - p - gamma * p * np.log(p))
        grad_neg = (1 - alpha) * p ** gamma * (p - gamma * (1 - p) * np.log(1 - p))
        grad = np.where(y_true == 1, grad_pos, grad_neg)

        hess = p * (1 - p)
        if hessian_mode == 'focal_weighted':
            alpha_t = np.where(y_true == 1, alpha, 1 - alpha)
            p_t = np.where(y_true == 1, p, 1 - p)
            focal_weight = alpha_t * (1 - p_t) ** gamma
            hess = focal_weight * hess

        hess = np.maximum(hess, 1e-5)

        return grad, hess

    return focal_loss_objective



class FocalLossLGBM(lgb.LGBMClassifier):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def predict_proba(self, X, **kwargs):
        if not hasattr(self, 'booster_'):
            raise ValueError("Model not fitted")

        raw_scores = self.booster_.predict(X, raw_score=True)
        probs = expit(raw_scores)

        return np.vstack((1.0 - probs, probs)).T


# ==========================================================



class Transform(BaseEstimator,TransformerMixin):
    """Every training and inner-validation split fits its own empirical ranks."""
    def __init__(self,ninputs):
        self.ninputs=ninputs
    def fit(self,X,y=None):
        self.pools_={k:np.sort(X[k].dropna().to_numpy()) for k in VARS}
        self.levels_={c:X[c].astype('category').cat.categories for c in CATS}
        self.cols_=FIELDS+(['V','log_prior_fines'] if self.ninputs==7 else [])
        self.pct_=dict(zip(['P70','P75','P80','P90'],np.quantile(self.index(X),[.70,.75,.80,.90])))
        return self
    def index(self,X):
        v=np.zeros(len(X))
        for col,pool in self.pools_.items():
            z=X[col].fillna(np.median(pool))
            r=(pool.searchsorted(z,'left')+pool.searchsorted(z,'right'))/(2*len(pool))
            v+=(1-r if col==HOURS else r)/3
        return v
    def transform(self,X):
        z=X.assign(V=self.index(X))[self.cols_].copy()
        for col in self.cols_:
            if col in CATS:
                z[col]=pd.Categorical(z[col].where(z[col].isin(self.levels_[col])),categories=self.levels_[col])
            else:
                z[col]=z[col].astype('float32')
        return z

def prepare(a,b,ninputs,cutoff):
    pp=Pipeline([('features',Transform(ninputs))])
    xt=pp.fit_transform(a)
    xv=pp.transform(b)
    tr=pp[0]
    y=a.future.gt(cutoff).to_numpy(dtype=int)
    return xt,xv,tr,y,tr.index(a),tr.index(b)


ARGS={'F':0.,'N1':1.}
f=SimpleNamespace(BASE=BASE,FOCAL=dict(focal_loss_custom=focal_loss_custom,FocalLossLGBM=FocalLossLGBM))
def fit(A,B,y,v,c,arm,alpha,gamma,n,seed):
    pos=y==1
    args={**f.BASE,'n_estimators':n,'random_state':seed}
    if arm=='M0':
        w=np.ones(len(y))
        model=lgb.LGBMClassifier(**args,objective='binary')
    else:
        neg=round(1-alpha,8)
        if arm=='Local':mult=1+np.maximum(v-c,0)/(1-c)
        elif arm=='C':mult=np.full(len(y),(1+v[pos]).mean())
        else:mult=1+ARGS.get(arm,1)*v
        avg=1 if arm in ('C','U') else mult[pos].mean()
        w=np.where(pos,alpha*mult/avg,neg)
        expected=alpha*pos.sum()*((1+v[pos]).mean() if arm in ('C','U') else 1)
        assert abs(w[pos].sum()-expected)<1e-8 and (w[~pos]==neg).all()
        obj0=f.FOCAL['focal_loss_custom'](alpha,gamma,'bce_proxy')
        def obj(t,m):
            assert np.array_equal(t,y)
            p=np.clip(expit(m),1e-6,1-1e-6)
            return obj0(t,m)[0]*w/np.where(pos,alpha,neg),np.maximum(w*p*(1-p),1e-5)
        model=f.FOCAL['FocalLossLGBM'](**args,objective=obj)
    model.fit(A,y)
    bst=model.booster_
    return bst.predict(B,raw_score=True,num_threads=1),bst,w
