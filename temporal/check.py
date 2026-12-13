"""Check published aggregate identities; --work also compares a local rebuild."""
import argparse
import csv
import json
from math import isclose
from pathlib import Path

EXPECTED = Path(__file__).resolve().parent / "expected"
INPUTS = {"primary.csv", "metrics_raw.csv", "paired.csv", "switches.csv", "geo_summary.csv", "reliability.csv"}

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def equal(a, b):
    if a == b:
        return True
    try:
        return isclose(float(a), float(b), rel_tol=0, abs_tol=1e-10)
    except (ValueError, TypeError):
        return False

def verify():
    if not __debug__:
        raise RuntimeError("Run without -O")
    full = rows(EXPECTED/"metrics_raw.csv")
    assert len(full) == 660
    for r in full:
        n, p, k, h, o, tp, fn, tn, fp = [int(r[key]) for key in "n positives K H O TP FN TN FP".split()]
        assert k == (n * int(r['budget']) + 99) // 100
        assert tp == h + o and p == tp + fn and n == tp + fn + tn + fp and k == tp + fp
        for key, value in dict(F2=5*tp/(4*p+k), Precision=tp/k, Recall=tp/p, FPR=fp/(n-p)).items():
            assert equal(r[key], value)
    index = {(r["scenario"], r["arm"], r["budget"]):r for r in full}
    assert len(index) == len(full)
    primary = rows(EXPECTED/"primary.csv")
    assert len(primary) == 24
    for r in primary:
        assert r == index[r["scenario"],r["arm"],"5"]
        assert r['n'] == "15197" and r['K'] == "760"
    for r in rows(EXPECTED/"geo_summary.csv"):
        fold = [index["geo"+str(i)+r["inputs"],r["arm"],"5"] for i in range(5)]
        for k in "n positives high_pos K H O TP".split():
            assert int(r[k]) == sum(int(v[k]) for v in fold)
        for k in ("AP","ROC_AUC"):
            assert equal(r["macro_"+k],sum(float(v[k]) for v in fold)/5)
    paired = rows(EXPECTED/"paired.csv")
    assert len(paired) == 336
    for r in paired:
        def metric(a):
            return float(index[r["scenario"],r[a],"5"][r["metric"]])
        assert equal(metric("arm") - metric("ref"),r["delta"])
        assert r["R"] == r["valid"] == "5000" and float(r['lo']) <= float(r['hi'])
    sensitivity = rows(EXPECTED/"metrics.csv")
    assert len(sensitivity) == 155
    for r in sensitivity:
        assert int(r["TP"]) == int(r["H"])+int(r["O"])
        for w in (1, 1.5, 2, 3, 5):
            assert equal(float(r["H"])*w+float(r["O"]),r["U"+str(w)])
    for table, count in [("contrasts.csv",3198),("interactions.csv",1148)]:
        contrasts = rows(EXPECTED/table)
        assert len(contrasts) == count
        for r in contrasts:
            assert equal(float(r["estimate"])-float(r["reference"]), r["delta"])
            assert r["R"] == "5000" and float(r["lo"]) <= float(r["hi"])
    assert json.loads((EXPECTED/"event_audit.json").read_text(encoding="utf8"))["dev_eval_events"]["shared_keys"] == 0
    print("Aggregate checks passed: 660 rows, 336 paired estimates, 155 budget rows, 3198 contrasts, 1148 interactions.")
    print("At 760 reviews, five-input F vs Local: H 127 vs 134, O 22 vs 19, TP 149 vs 153.")
    assert [(int(index["main5",a,"5"]["H"]),int(index["main5",a,"5"]["O"])) for a in ("F","Local")] == [(127,22),(134,19)]

def compare(work):
    for expected in sorted(EXPECTED.glob("*.csv")):
        name = expected.name
        path = work/("inputs" if name in INPUTS else "tables")/("metrics.csv" if name=="metrics_raw.csv" else name)
        a,b = rows(expected),rows(path)
        assert len(a) == len(b), name
        for i,(left,right) in enumerate(zip(a,b),2):
            assert left.keys() == right.keys(), name
            for k,v in left.items():
                if not equal(v,right[k]):
                    raise ValueError(f"{name}, row {i}, {k}: expected {v}, obtained {right[k]}")
        print("Reproduced",name,len(a))
    event = json.loads((work/"inputs/event_audit.json").read_text(encoding="utf8"))
    recorded = json.loads((EXPECTED/"event_audit.json").read_text(encoding="utf8"))
    for key,value in event.items():
        assert recorded[key] == value, key
    print("Matched event audit fields:",sorted(event))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path)
    args=parser.parse_args()
    verify()
    if args.work:
        compare(args.work)
