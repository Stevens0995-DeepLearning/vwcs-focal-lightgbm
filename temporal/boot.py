"""Paired percentile bootstrap of locked predictions, not model retraining.

Usage: python -B boot.py scores.csv.gz state --reps 5000
The output CSV goes to stdout. One row per CCN, in original roster order.
"""
import numpy as np
import pandas as pd


SEED = 20261213
PAIRS = (('N1', 'F'), ('Local', 'F'), ('N1', 'M0'), ('Local', 'M0'),
         ('N1', 'U'), ('U', 'C'), ('F', 'M0'))


def _ratio(num, den):
    return np.divide(num, den, out=np.full(len(den), np.nan), where=den > 0)


def _counts(n, B, state, rng):
    if state is not None:
        g = int(state.max()) + 1
        return rng.multinomial(g, np.full(g, 1/g), size=B)[:, state].astype(np.int32)
    draw = rng.integers(0, n, (B, n), dtype=np.int32)
    draw += np.arange(B, dtype=np.int32)[:, None] * n
    return np.bincount(draw.ravel(), minlength=B*n).reshape(B, n).astype(np.int32)


def paired(d, unit, R=5000):
    """One roster, one fixed set of scores. Differences are arm minus ref.

    AP groups exactly tied scores; queues resolve ties by original row order.
    Each replicate uses ceil(5% of its own size), including for state clusters.
    AP and high recall omit replicates with undefined denominators (see valid).
    lo4/hi4 are 98.75% marginal intervals, for a prespecified family of four
    comparisons only, not simultaneous coverage of the entire output.
    """
    if unit not in ('facility', 'state') or not isinstance(R, (int, np.integer)) or R < 1:
        raise ValueError('Expected unit=facility or state, and positive integer R')
    n = len(d)
    if not n or d.ccn.isna().any() or not d.ccn.is_unique:
        raise ValueError('Expected one row per known CCN')
    if not d[['y', 'high']].isin([0, 1]).all().all():
        raise ValueError('Expected binary observed y and high, without missing values')
    y = d.y.to_numpy(dtype=bool)
    high = d.high.to_numpy(dtype=bool)
    state = None
    if unit == 'state':
        if d.state.isna().any() or d.state.nunique() < 2:
            raise ValueError('State bootstrap requires at least two known states')
        state = np.unique(d.state.to_numpy(), return_inverse=True)[1].ravel()
    pairs = [(a, b) for a, b in PAIRS if 's_'+a in d and 's_'+b in d]
    if not pairs:
        raise ValueError('No comparable score columns')
    index, sqerr, result = {}, {}, {}
    for arm in sorted({k for pair in pairs for k in pair}):
        s = d['s_'+arm].to_numpy(dtype=float)
        if not np.isfinite(s).all():
            raise ValueError(f'Invalid raw scores: {arm}')
        order = np.argsort(-s, kind='stable')
        pos = np.flatnonzero(y[order])
        # Last roster row, and last positive, in each positive's tie block.
        ends = np.searchsorted(-s[order], -s[order[pos]], side='right') - 1
        pend = np.searchsorted(pos, ends, side='right') - 1
        index[arm] = order, pos, ends, pend, high[order[pos]]
        metrics = ['AP', 'H', 'O', 'TP', 'high_recall']
        if 'p_'+arm in d:
            p = d['p_'+arm].to_numpy(dtype=float)
            if not ((p >= 0) & (p <= 1)).all():
                raise ValueError(f'Invalid probabilities: {arm}')
            sqerr[arm] = (p-y)**2
            metrics.append('Brier')
        result[arm] = {m: np.empty(R+1) for m in metrics}

    rng = np.random.default_rng(SEED)
    # Row 0 is the observed cohort and does not consume a bootstrap draw.
    for start in range(0, R+1, 48):
        block = slice(start, min(start+48, R+1))
        w = _counts(n, block.stop-start-int(start == 0), state, rng)
        if start == 0:
            w = np.vstack((np.ones(n, np.int32), w))
        size = w.sum(axis=1)
        k = (size + 19) // 20
        for arm, (order, pos, ends, pend, hi) in index.items():
            dst = result[arm]
            cnt = w[:, order[pos]]
            cumulative = w[:, order].cumsum(axis=1, dtype=np.int32)
            true = cnt.cumsum(axis=1)
            prec = true[:, pend] / np.maximum(cumulative[:, ends], 1)
            dst['AP'][block] = _ratio((prec * cnt).sum(axis=1), cnt.sum(axis=1))
            # Count only the copies of each positive inside the budget.
            kept = np.clip(k[:, None] - cumulative[:, pos] + cnt, 0, cnt)
            h = kept[:, hi].sum(axis=1)
            tp = kept.sum(axis=1)
            dst['H'][block], dst['O'][block], dst['TP'][block] = h, tp-h, tp
            dst['high_recall'][block] = _ratio(h, cnt[:, hi].sum(axis=1))
            if arm in sqerr:
                dst['Brier'][block] = np.einsum('ij,j->i', w, sqerr[arm]) / size

    rows = []
    for a, b in pairs:
        for metric in result[a]:
            if metric not in result[b]:
                continue
            diff = result[a][metric] - result[b][metric]
            valid = diff[1:][np.isfinite(diff[1:])]
            q = (np.quantile(valid, [.025, .975, .025/4, 1-.025/4])
                 if len(valid) else np.full(4, np.nan))
            rows.append(dict(arm=a, ref=b, unit=unit, metric=metric, delta=diff[0],
                             lo=q[0], hi=q[1], lo4=q[2], hi4=q[3], R=R, valid=len(valid)))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    import argparse
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions')
    parser.add_argument('unit', choices=['facility', 'state'])
    parser.add_argument('--reps', type=int, default=5000)
    args = parser.parse_args()
    frame = pd.read_csv(args.predictions, dtype={'ccn': str}, float_precision='round_trip')
    paired(frame, args.unit, args.reps).to_csv(sys.stdout, index=False)
