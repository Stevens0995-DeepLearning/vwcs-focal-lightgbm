"""Recalculate held-out temporal point estimates, not training or confidence intervals."""
from pathlib import Path
import csv
import gzip
import itertools
import math

HERE = Path(__file__).resolve().parent


def require(ok, why):
    if not ok:
        raise ValueError(why)


def calculate(rows, arm):
    data = [(float(r['s_'+arm]), int(r['tie_'+arm]), int(r['y']),
             int(r['high']), float(r['p_'+arm])) for r in rows]
    require(all(math.isfinite(s) and y in (0, 1) and h in (0, 1) and 0 <= p <= 1
                for s, t, y, h, p in data), 'Invalid scores or binary fields')
    data.sort(key=lambda x: (-x[0], x[1]))
    n = len(data)
    positives = sum(r[2] for r in data)
    hp = sum(r[2]*r[3] for r in data)
    brier = math.fsum((p-y)**2 for s, t, y, h, p in data)/n
    # AP credits all recall increments at the end of each tied score block.
    seen = hits = 0
    ap = concordance = 0.0
    for score, block in itertools.groupby(data, key=lambda x: x[0]):
        group = list(block)
        require(all(x[1] == i for i, x in enumerate(group)), 'Invalid tie order')
        pos = sum(x[2] for x in group)
        neg = len(group) - pos
        concordance += (hits + 0.5*pos)*neg
        seen += len(group)
        hits += pos
        ap += pos*hits/seen/positives
    auc = concordance/(positives*(n-positives))
    for b in [1, 3, 5, 10, 15]:
        k = (b*n+99)//100
        top = data[:k]
        h = sum(r[2]*r[3] for r in top)
        tp = sum(r[2] for r in top)
        other = tp-h
        result = dict(K=k, n=n, P=positives, HP=hp, H=h, O=other, TP=tp, FP=k-tp,
                      FN=positives-tp, AP=ap, ROC_AUC=auc, Brier=brier,
                      Precision=tp/k, Recall=tp/positives, F2=5*tp/(4*positives+k),
                      recall_H=h/hp, recall_O=other/(positives-hp),
                      boundary_tie=int(data[k-1][0] == data[k][0]))
        for lam in (1, 1.5, 2, 3, 5):
            result['U'+str(lam)] = lam*h+other
        yield b, result


def replay():
    with (HERE/'reference.csv').open(encoding='utf8', newline='') as fh:
        target = {(r['scenario'], r['arm'], int(r['budget'])): r for r in csv.DictReader(fh)}
    require(len(target) == 155, 'Incomplete reference matrix')
    count = 0
    for panel in ['main5', 'main7', 'fixed5', 'fixed7', 'P1', 'P2', 'P3', 'P4', 'P5']:
        with gzip.open(HERE/(panel+'.csv.gz'), 'rt', encoding='ascii', newline='') as fh:
            rows = list(csv.DictReader(fh))
        require(len(rows) == 15197, panel)
        for arm in ('F', 'Local', 'N1') + (() if panel.startswith('P') else ('M0',)):
            for budget, estimates in calculate(rows, arm):
                ref = target.pop((panel, arm, budget))
                for metric, x in estimates.items():
                    require(math.isclose(x, float(ref[metric]), rel_tol=0, abs_tol=1e-10),
                            f'{panel} {arm} {budget}% {metric}: {x} vs {ref[metric]}')
                    count += 1
                if budget == 5:
                    print(f"{panel:7} {arm:5} AP={estimates['AP']:.5f} "
                          f"Brier={estimates['Brier']:.5f} K={estimates['K']} "
                          f"H={estimates['H']} O={estimates['O']} TP={estimates['TP']}")
    require(not target, 'Unchecked results remain')
    print(f'PASS: 31 fits x 5 budgets; {count} numerical comparisons.')


if __name__ == '__main__':
    replay()
