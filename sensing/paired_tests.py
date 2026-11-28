"""Exact McNemar tests on the same scenarios. Usage: python -I paired_tests.py <folder of run logs>"""
import re, sys
from math import comb
from pathlib import Path
import pandas as pd

runs = {}
for f in Path(sys.argv[1]).glob("*.txt"):
    m = re.match(r"(.+)_(clean|miss\d+|noise\d+|delay\d)_(raw|kf)_s(\d+)_e250\.txt$", f.name)
    if not m:
        continue
    text = f.read_text(errors="ignore")
    cases = lambda kind: {int(x) for x in re.findall(rf"{kind} cases:([ \d]*)", text)[-1].split()}
    fail = cases("Collision") | cases("Timeout")
    rate = float(re.findall(r"Testing success rate: ([\d.]+)", text)[-1])
    assert abs(1 - len(fail) / 250 - rate) < 1e-4, f.name
    runs[m[1], m[2], m[3], int(m[4])] = fail
print("runs read:", len(runs))

def mcnemar(a, b):
    """a, b: failure sets keyed by (seed, episode). Two-sided exact p."""
    only_a, only_b = len(a - b), len(b - a)
    n, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return only_a, only_b, p

def pooled(model, cond, tr):
    return {(s, e) for s in (42, 1042, 2042) for e in runs[model, cond, tr, s]}

rows = []
conds = ["clean", "miss10", "miss20", "miss30", "noise10", "noise20", "delay1", "delay2"]
for model in ["Ours_GST", "GST_predictor_rand"]:
    for c in conds:
        fixed, broke, p = mcnemar(pooled(model, c, "raw"), pooled(model, c, "kf"))
        rows.append(("filter", model, c, fixed, broke, p))
        if c != "clean":
            better, worse, p = mcnemar(pooled(model, "clean", "raw"), pooled(model, c, "raw"))
            rows.append(("error_vs_clean", model, c, better, worse, p))
for c in conds:
    for tr in ["raw", "kf"]:
        a, b, p = mcnemar(pooled("GST_predictor_rand", c, tr), pooled("Ours_GST", c, tr))
        rows.append(("ours_vs_crowdnav_" + tr, "both", c, a, b, p))
t = pd.DataFrame(rows, columns=["comparison", "model", "condition", "better", "worse", "p"])
# Holm correction across every test in this table
order = t.p.sort_values().index
running = 0.0
for rank, i in enumerate(order):
    running = max(running, min(1.0, (len(t) - rank) * t.p[i]))
    t.loc[i, "p_holm"] = running
t.to_csv("paired_tests.csv", index=False)
pd.set_option("display.width", 150)
print(t.to_string(index=False, formatters={"p": "{:.2g}".format, "p_holm": "{:.2g}".format}))
