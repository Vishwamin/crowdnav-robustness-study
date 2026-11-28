"""Success rate against error level. Usage: python plot_results.py summary_all_seeds.csv"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

d = pd.read_csv(sys.argv[1])
g = d.groupby(["model", "tracker", "condition"]).success
mean, sd = g.mean() * 100, g.std() * 100
panels = [("Missed detections", "probability (%)", ["clean", "miss10", "miss20", "miss30"], [0, 10, 20, 30]),
          ("Position noise", "standard deviation (cm)", ["clean", "noise10", "noise20"], [0, 10, 20]),
          ("Delay", "seconds", ["clean", "delay1", "delay2"], [0, 0.25, 0.5])]
models = [("Ours_GST", "Ours", "#2a78d6", "o"), ("GST_predictor_rand", "CrowdNav++", "#eb6834", "s")]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
for ax, (title, xlabel, conds, x) in zip(axes, panels):
    for model, name, colour, marker in models:
        for track, style, face, label in [(0, "-", colour, "no filter"), (1, "--", "white", "Kalman filter")]:
            ax.errorbar(x, [mean[model, track, c] for c in conds], yerr=[sd[model, track, c] for c in conds],
                        color=colour, linestyle=style, marker=marker, markerfacecolor=face, linewidth=2,
                        markersize=6, capsize=3, label=f"{name}, {label}")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_xticks(x)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("success rate (%)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig("success_vs_error.png", dpi=250)
