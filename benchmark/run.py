"""Reconstruct Ref-F and run the paired benchmark experiments from the prior public archive."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
CORE = "VWCS_Reproducibility_Package_1.0.4.8"
SEED = 42
B = 2000


def inputs(path):
    with ZipFile(path) as archive:
        def read(name):
            return archive.read(CORE + "/" + name)
        def csv(name):
            return pd.read_csv(io.BytesIO(read(name)), float_precision="round_trip").set_index("sample_id")
        data = read("data/benchmark/NH_ProviderInfo_Combine.csv")
        assert hashlib.sha256(data).hexdigest() == "91bd7da4953eb9763ccdcd4ed147d4b0c79049e99801536682873592b392d6c5"
        x = pd.read_csv(io.BytesIO(data), low_memory=False)
        aux = csv("revision/vulnerability/vulnerability_auxiliary.csv").loc[x.index]
        protocol = json.loads(read("revision/common_protocol/protocol.json"))
        hist = "historical/focal_lgbm/"
        selected = json.loads(read(hist + "experiment_metadata.json"))["selected_parameters"]
        assert selected == dict(alpha=.9, gamma=.25, hessian_mode="bce_proxy", n_estimators=931)
        archived = pd.concat([csv(hist + f + "_predictions.csv") for f in ("validation", "test")])
    y = x.pop("Target_Penalty").to_numpy(dtype=int)
    assert list(x) == protocol["columns"] and np.array_equal(y, aux.y_true)
    for name in x.columns:
        x[name] = x[name].astype("float32" if pd.api.types.is_numeric_dtype(x[name]) else "category")
    # Preserve shuffled row order; the old list files alone only establish membership.
    dev, test = train_test_split(np.arange(len(x)), test_size=.1, random_state=42, stratify=y)
    tr, val = train_test_split(dev, test_size=.2222, random_state=42, stratify=y[dev])
    tu, ca = train_test_split(val, test_size=.5, random_state=43, stratify=y[val])
    groups = dict(train=tr, tune=tu, calibration=ca, test=test)
    for label, ix in groups.items():
        assert hashlib.sha256(ix.astype("<i8").tobytes()).hexdigest() == protocol["splits"][label]["sample_id_sha256"]
        assert aux.loc[ix, "split"].eq(label).all()
    scores = []
    for field in ("staff_hours", "adl_decline_pct", "cycle1_deficiencies"):
        ref = np.sort(aux.loc[tr, field].dropna())
        values = aux[field].fillna(np.median(ref))
        rank = (ref.searchsorted(values, "left") + ref.searchsorted(values, "right")) / (2 * len(ref))
        scores.append(1 - rank if field == "staff_hours" else rank)
    index = np.mean(scores, axis=0)
    np.testing.assert_allclose(index, aux.V_i, rtol=0, atol=2e-15)
    v = aux.V_i.to_numpy()
    cutoff = np.quantile(v[tr], .75)
    assert np.array_equal(v >= cutoff, aux.high_V)
    assert np.all(x.iloc[:, 13:].to_numpy() == 0)
    return x, y, v, cutoff, tr, tu, ca, test, archived, protocol


def encode(x, tr):
    cats = x.select_dtypes("category").columns.tolist()
    nums = x.columns.difference(cats, sort=False).tolist()
    w = x.copy()
    for c in cats:
        w[c] = w[c].astype(object).fillna("__missing__")
    t = ColumnTransformer([
        ("num", Pipeline([("med", SimpleImputer(strategy="median")), ("std", StandardScaler())]), nums),
        ("cat", Pipeline([("missing", SimpleImputer(strategy="constant", fill_value="__missing__")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cats)])
    return pd.DataFrame(t.fit(w.loc[tr]).transform(w).astype("float32"), index=x.index)


def weights(arm, y, v, cutoff):
    pos = y == 1
    w = np.where(pos, .9, .1)
    m = 1 + v[pos]
    if arm == "U":
        w[pos] *= m
    elif arm == "C":
        w[pos] *= m.mean()
    elif arm == "Local":
        m = 1 + np.maximum(v[pos] - cutoff, 0) / (1 - cutoff)
        w[pos] *= m / m.mean()
    elif arm == "N1":
        w[pos] = .9 * m / m.mean()
    elif arm == "BCE":
        return np.ones(len(y))
    elif arm not in ("F", "Ref-F"):
        raise ValueError(arm)
    return w


def objective(arm, y, w):
    if arm == "BCE":
        return "binary"
    alpha, gamma = .9, .25

    def loss(labels, raw):
        assert np.array_equal(y, labels)
        p = np.clip(expit(raw), 1e-6, 1 - 1e-6)
        gp = -alpha * (1-p)**gamma * (1-p-gamma*p*np.log(p))
        gn = (1-alpha) * p**gamma * (p-gamma*(1-p)*np.log(1-p))
        g = np.where(labels == 1, gp, gn)
        if arm == "Ref-F":
            return g, np.maximum(p*(1-p), 1e-5)
        return g*w/np.where(labels == 1, .9, .1), np.maximum(w*p*(1-p), 1e-5)

    return loss


def draws(y, setting):
    # Preserve the three archived RNG sequences, all stratified and paired.
    rng = np.random.default_rng(SEED)
    w = np.zeros((B, len(y)), dtype=np.int16)
    for group in ([0, 1] if setting == "fixed" else [1, 0]):
        idx = np.flatnonzero(y == group)
        if setting == "reference":
            picks = rng.choice(idx, (B, len(idx)))
            w += np.stack([np.bincount(a, minlength=len(y)) for a in picks]).astype(np.int16)
        else:
            w[:, idx] = rng.multinomial(len(idx), np.ones(len(idx))/len(idx), size=B)
    return w


def boot(y, s, w):
    order = np.argsort(-s, kind="stable")
    end = np.r_[np.flatnonzero(np.diff(s[order])), len(y)-1]
    result = []
    for batch in np.array_split(w, 20):
        z = batch[:, order]
        n = z.cumsum(axis=1)[:, end]
        tp = (z*y[order]).cumsum(axis=1)[:, end]
        result.extend((np.diff(tp, axis=1, prepend=0)*tp/np.maximum(n, 1)).sum(axis=1)/tp[:, -1])
    return np.array(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=HERE.parent / (CORE + ".zip"))
    p.add_argument("--out", type=Path, default=Path("benchmark_results"))
    p.add_argument("--retune", action="store_true", help="Repeat the three-candidate search for Table 6.")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Do not use -O: it disables integrity checks.")
    args.out.mkdir(parents=True, exist_ok=True)
    x, y, v, cutoff, tr, tu, ca, te, archive, protocol = inputs(args.archive)
    rf = np.r_[tr, tu]
    yt, high = y[te], v[te] >= cutoff
    assert len(te) == 1470 and yt.sum() == 73 and (high & (yt == 1)).sum() == 38
    estimates, contrasts, matches, grid = [], [], [], []
    scores, summaries = {}, {}
    settings = pd.read_csv(HERE / "expected.csv").set_index(["protocol", "inputs", "rule"])
    pred = pd.DataFrame(dict(sample_id=te, y_true=yt, high_V=high))
    refit = pd.DataFrame(dict(sample_id=rf, y_true=y[rf], V=v[rf]))
    native = {16: x, 13: x.iloc[:, :13], 5: x.iloc[:, 3:8]}
    transformed = {n: encode(native[n], tr) for n in (5, 16)}

    def fit_one(stage, n, arm):
        z = native[n] if stage == "reference" else transformed[n]
        expected = settings.loc[(stage, n, arm)]
        leaves, depth, rounds = (int(expected[k]) for k in ["leaves", "depth", "rounds"])
        params = dict(protocol["common_parameters"])
        if stage == "reference":
            del params["verbosity"], params["boost_from_average"]
            params["n_jobs"] = 1
        if stage == "tuned" and args.retune:
            ws = weights(arm, y[tr], v[tr], cutoff)
            for l, d in protocol["grid"]:
                params.update(num_leaves=l, max_depth=d, objective=objective(arm, y[tr], ws))
                trial = lgb.LGBMClassifier(**params)
                trial.fit(z.loc[tr], y[tr], eval_set=[(z.loc[tu], y[tu])],
                          eval_metric=lambda target, score: ("AP", ap(target, score), True),
                          callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
                grid.append(dict(inputs=n, rule=arm, leaves=l, depth=d, rounds=trial.best_iteration_,
                                 tune_AP=trial.best_score_["valid_0"]["AP"]))
            selected = max(grid[-len(protocol["grid"]):], key=lambda row: row["tune_AP"])
            assert [selected[k] for k in ["leaves", "depth", "rounds"]] == [leaves, depth, rounds]
        w = weights(arm, y[rf], v[rf], cutoff)
        if stage == "fixed":
            refit[arm] = w
        params.update(num_leaves=leaves, max_depth=depth, n_estimators=rounds,
                      objective=objective(arm, y[rf], w))
        clf = lgb.LGBMClassifier(**params).fit(z.loc[rf], y[rf])
        assert clf.booster_.current_iteration() == rounds
        margins = clf.booster_.predict(z.loc[np.r_[ca, te]], raw_score=True, num_threads=1)
        platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000, random_state=42)
        probs = platt.fit(margins[:len(ca), None], y[ca]).predict_proba(margins[:, None])[:, 1]
        if stage == "reference" and n != 5:
            targets = archive.loc[np.r_[ca, te]]
            assert np.array_equal(targets.y_true, y[np.r_[ca, te]])
            for key, a in [("raw_margin", margins), ("y_prob_raw", expit(margins)), ("y_prob_calibrated", probs)]:
                diff = abs(targets[key].to_numpy()-a)
                for label, dx in [("calibration", diff[:len(ca)]), ("test", diff[len(ca):])]:
                    matches.append(dict(inputs=n, split=label, column=key, exact=int((dx==0).sum()),
                                        n=len(dx), max_abs_error=dx.max()))
                np.testing.assert_allclose(diff, 0, rtol=0, atol=1e-10)
        score, prob = margins[len(ca):], probs[len(ca):]
        k = (stage, n, arm)
        scores[k] = expit(score) if stage == "reference" else score
        pred["_".join(map(str, k))+"_margin"] = score
        pred["_".join(map(str, k))+"_prob"] = prob
        picks = np.argsort(-score, kind="stable")[:74]
        h = int(yt[picks] @ high[picks])
        o = int(yt[picks].sum())-h
        result = dict(protocol=stage, inputs=n, rule=arm, rounds=rounds, leaves=leaves, depth=depth,
                      AP=ap(yt, scores[k]), Brier=np.mean((prob-yt)**2), H74=h, O74=o,
                      weight_positive=w[y[rf]==1].sum(), slope=platt.coef_[0,0], intercept=platt.intercept_[0])
        print(stage, n, arm, rounds, result["AP"], h, o, flush=True)
        for item in ("AP", "Brier", "H74", "O74"):
            if not pd.isna(expected[item]):
                np.testing.assert_allclose(result[item], expected[item], rtol=0, atol=1e-10)
        summaries[k] = result
        estimates.append(result)

    for stage, n, arm in settings.index:
        fit_one(stage, n, arm)
    for a, b in (("U", "C"), ("N1", "F")):
        np.testing.assert_allclose(refit[a].sum(), refit[b].sum(), rtol=0, atol=1e-10)
    for stage in ("reference", "tuned", "fixed"):
        w = draws(yt, stage)
        for row in pd.read_csv(HERE/"contrasts.csv").query("protocol == @stage").itertuples(index=False):
            l = (stage, row.left_n, row.left)
            r = (stage, row.right_n, row.right)
            delta = summaries[l]["AP"] - summaries[r]["AP"]
            lo, hi = np.quantile(boot(yt, scores[l], w) - boot(yt, scores[r], w), [.025, .975])
            np.testing.assert_allclose([delta, lo, hi], [row.delta, row.lower95, row.upper95], rtol=0, atol=1e-10)
            contrasts.append(dict(protocol=stage, left_n=l[1], left=l[2], right_n=r[1], right=r[2],
                                  delta=delta, lower95=lo, upper95=hi, B=B, seed=SEED,
                                  delta_H=summaries[l]["H74"]-summaries[r]["H74"],
                                  delta_O=summaries[l]["O74"]-summaries[r]["O74"]))
    for name, data in (("metrics", estimates), ("paired", contrasts), ("matches", matches),
                       ("refit_weights", refit), ("predictions", pred), ("grid", grid)):
        if len(data):
            pd.DataFrame(data).to_csv(args.out/(name+".csv"), index=False)
    print("Passed:", len(estimates), "fits;", len(contrasts), "paired differences.")


if __name__ == "__main__":
    main()
