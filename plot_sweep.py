"""Parse the evaluation logs in logs/ and produce results/summary.csv and results/crowd_size_sweep.png.
Log files are named <method>_n<pedestrians>.txt, e.g. ours_n30.txt. Each must contain the final
'Testing success rate: ...' line printed by the GenSafeNav test.py."""
import re, csv, glob, os
from math import sqrt
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

N = 250  # episodes per run (test_size in test.py)
LABELS = {"ours": "Ours (uncertainty-aware)", "crowdnavpp": "CrowdNav++ (no uncertainty)",
          "orca": "ORCA (rule-based)", "socialforce": "Social Force (rule-based)"}
PAT = re.compile(r"Testing success rate: ([\d.]+), collision rate: ([\d.]+), timeout rate: ([\d.]+), "
                 r"nav time: ([\d.]+), path length: ([\d.]+), average intrusion ratio: ([\d.]+)%")

def wilson(k, n=N, z=1.96):
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d
    h = z * sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return c - h, c + h

rows = []
for path in sorted(glob.glob("logs/*_n*.txt")):
    m = re.match(r"(\w+)_n(\d+)\.txt", os.path.basename(path))
    if not m or m.group(1) not in LABELS: continue
    hits = PAT.findall(open(path, errors="ignore").read())
    if not hits: print("no summary line in", path); continue
    sr, cr, tr, nt, pl, it = map(float, hits[-1])
    rows.append(dict(method=m.group(1), pedestrians=int(m.group(2)), success=round(sr*N), collisions=round(cr*N),
                     timeouts=round(tr*N), episodes=N, success_pct=round(sr*100, 1), collision_pct=round(cr*100, 1),
                     timeout_pct=round(tr*100, 1), nav_time_s=nt, path_length_m=pl, intrusion_pct=it))
os.makedirs("results", exist_ok=True)
with open("results/summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

fig, ax = plt.subplots(2, 2, figsize=(10, 7.5))
for key in ("ours", "crowdnavpp", "orca"):
    rs = sorted([r for r in rows if r["method"] == key], key=lambda r: r["pedestrians"])
    if len(rs) < 2: continue
    xs = [r["pedestrians"] for r in rs]
    for a, field, title in [(ax[0][0], "success", "Success rate (95% CI)"), (ax[0][1], "collisions", "Collision rate (95% CI)")]:
        ys = [r[field]/N*100 for r in rs]; ci = [wilson(r[field]) for r in rs]
        a.errorbar(xs, ys, yerr=[[y-c[0]*100 for y, c in zip(ys, ci)], [c[1]*100-y for y, c in zip(ys, ci)]],
                   marker="o", capsize=3, label=LABELS[key]); a.set_title(title)
    ax[1][0].plot(xs, [r["intrusion_pct"] for r in rs], marker="o", label=LABELS[key]); ax[1][0].set_title("Avg intrusion ratio (%)")
    ax[1][1].plot(xs, [r["nav_time_s"] for r in rs], marker="o", label=LABELS[key]); ax[1][1].set_title("Avg navigation time (s)")
for a in ax.flat:
    a.set_xlabel("Pedestrians (policies trained with 20)"); a.set_xticks([10, 20, 30]); a.grid(alpha=.3)
ax[0][0].legend(fontsize=8)
fig.suptitle("Crowd-size robustness of pretrained navigation policies (250 episodes each, one checkpoint, one seed)", fontsize=10)
fig.tight_layout(); fig.savefig("results/crowd_size_sweep.png", dpi=150)
print("wrote results/summary.csv and results/crowd_size_sweep.png from", len(rows), "logs")
