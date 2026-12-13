"""Fixed-parameter CMS input-by-weight refits. No evaluation outcomes are read.

Run with python -B train.py in a fresh copy without training/.
Uses only the three named input matrices and original model code in core.py.
"""
import hashlib
import json
import os
from pathlib import Path
import platform

for var in ('MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from core import BASE, CATS, DEFS, FIELDS, HOURS, Transform, fit

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'inputs'
OUTPUT = ROOT / 'training'
TREATMENTS = {'A': [], 'B': ['V'], 'C': ['log_prior_fines'],
              'D': ['V', 'log_prior_fines'], 'E': ['adl']}
ARMS = ['F', 'Local', 'N1']
PARAMS = (0.90, 0.25, 100)
SEED = 42


def read(path):
    return pd.read_csv(path, dtype={'ccn': str}, float_precision='round_trip')


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=lambda x: x.item(),
                               allow_nan=False, ensure_ascii=False), encoding='utf-8')


def sha(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


class Matched(Transform):
    """Keep ranks and categories the same; vary only inputs passed to the tree."""
    def __init__(self, condition):
        super().__init__(5)
        self.condition = condition

    def fit(self, X, y=None):
        super().fit(X, y)
        self.cols_ = FIELDS + TREATMENTS[self.condition]
        return self


def transformed(tag, train, held):
    pipe = Pipeline([('features', Matched(tag))])
    a = pipe.fit_transform(train)
    b = pipe.transform(held)
    return a, b, pipe[0]


def train_one(tag, dev, test, y, threshold, splits):
    out = OUTPUT / tag
    out.mkdir()
    cols = FIELDS + ['adl', 'log_prior_fines']
    x, z = dev[cols].copy(), test[cols].copy()
    oof = {a: np.full(len(y), np.nan) for a in ARMS}
    ids = np.full(len(y), -1)
    fold_info = []
    for j, (ii, jj) in enumerate(splits):
        assert np.all(ids[jj] == -1) and not np.intersect1d(ii, jj).size
        ids[jj] = j
        xt, xv, tr = transformed(tag, x.iloc[ii], x.iloc[jj])
        v, q = tr.index(x.iloc[ii]), tr.pct_['P75']
        fold_info.append(dict(fold=j, train_n=len(ii), held_n=len(jj), p75=q))
        for a in ARMS:
            raw, _, _ = fit(xt, xv, y[ii], v, q, a, *PARAMS, SEED)
            oof[a][jj] = raw
    assert (ids >= 0).all()

    xt, xv, tr = transformed(tag, x, z)
    v, vv, q = tr.index(x), tr.index(z), tr.pct_['P75']
    weights = pd.DataFrame(dict(ccn=dev.ccn, state=dev.State, V=v, y=y, fold=ids))
    predictions = pd.DataFrame(dict(ccn=test.ccn, state=test.State, V=vv,
                                    high=vv >= q, cutoff=threshold))
    cfg = dict(scenario=tag, features=tr.cols_, p75=q, threshold=threshold,
               levels={k: list(tr.levels_[k]) for k in CATS},
               n=len(y), positives=y.sum(), eval_n=len(test), folds=fold_info,
               same_ccn=len(set(dev.ccn) & set(test.ccn)), base=BASE, seed=SEED,
               platt=dict(C=1.0, max_iter=1000, random_state=SEED), arms={})
    np.savez_compressed(out / 'ranks.npz', hours=tr.pools_[HOURS], adl=tr.pools_['adl'],
                        deficiencies=tr.pools_[DEFS])
    pos = y == 1
    for a in ARMS:
        assert np.isfinite(oof[a]).all()
        cal = LogisticRegression(**cfg['platt']).fit(oof[a][:, None], y)
        raw, model, w = fit(xt, xv, y, v, q, a, *PARAMS, SEED)
        dest = out / f'{a}.txt'
        model.save_model(str(dest))
        replay = lgb.Booster(model_file=str(dest)).predict(xv, raw_score=True, num_threads=1)
        assert np.array_equal(raw, replay) and np.isfinite(raw).all()
        assert model.num_trees() == PARAMS[2]
        assert np.isclose(w[pos].sum(), PARAMS[0] * pos.sum(), rtol=0, atol=1e-9)
        assert np.all(w[~pos] == 0.1)
        weights['w_' + a], weights['oof_' + a] = w, oof[a]
        predictions['s_' + a] = raw
        predictions['p_' + a] = cal.predict_proba(raw[:, None])[:, 1]
        cfg['arms'][a] = dict(alpha_gamma_trees=PARAMS, trees=model.num_trees(),
                              slope=cal.coef_[0, 0], intercept=cal.intercept_[0],
                              positive_mass=w[pos].sum(), negative_mass=w[~pos].sum(),
                              unique=np.unique(raw).size, reload_abs_error=abs(raw - replay).max())
    weights.to_csv(out / 'weights_oof.csv.gz', index=False, encoding='utf-8-sig')
    predictions.to_csv(out / 'locked.csv.gz', index=False, encoding='utf-8-sig')
    saved = read(out / 'locked.csv.gz')
    pd.testing.assert_frame_equal(saved, predictions, check_exact=True)
    if tag == 'A':
        archived = read(DATA / 'main5' / 'locked.csv.gz')
        pd.testing.assert_frame_equal(saved, archived[saved.columns], check_exact=True)
        cfg['archived_main5_match'] = dict(exact=True, rows=len(saved), columns=list(saved))
    else:
        reference = read(OUTPUT / 'A' / 'weights_oof.csv.gz')
        names = [k for k in weights if not k.startswith('oof_')]
        pd.testing.assert_frame_equal(weights[names], reference[names], check_exact=True)
    write(out / 'fit.json', cfg)
    print(tag, tr.cols_, 'OK', flush=True)


def main():
    if not __debug__:
        raise RuntimeError('Do not disable assertions')
    dev = read(DATA / 'dev.csv.gz')
    test = read(DATA / 'eval_features.csv.gz')
    assert 'future' not in test and dev[['prior', 'future']].notna().all().all()
    for frame in (dev, test):
        assert frame.ccn.is_unique and frame.ccn.notna().all()
    threshold = round(float(dev.prior.quantile(.95)), 6)
    y = dev.future.gt(threshold).to_numpy(dtype=int)
    splits = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(dev, y))
    OUTPUT.mkdir(exist_ok=False)
    for tag in TREATMENTS:
        train_one(tag, dev, test, y, threshold, splits)
    inputs = [DATA / x for x in ('dev.csv.gz', 'eval_features.csv.gz', 'main5/locked.csv.gz')]
    scripts = [ROOT / x for x in ('train.py', 'core.py', 'plan.md')]
    versions = dict(python=platform.python_version(), sklearn=sklearn.__version__,
                    lightgbm=lgb.__version__, scipy=scipy.__version__, numpy=np.__version__,
                    pandas=pd.__version__)
    frozen = [p for p in OUTPUT.rglob('*') if p.is_file()]
    write(OUTPUT / 'lock.json', dict(versions=versions,
          frozen_at_utc=pd.Timestamp.now(tz='UTC').isoformat(),
          files={p.relative_to(ROOT).as_posix(): sha(p) for p in inputs + scripts + frozen}))
    print('Matched fit, OOF calibration and exact replay checks passed.', flush=True)


if __name__ == '__main__':
    main()
