"""Run every condition, one process each, and collect results into a CSV.
Safe to stop and restart: finished runs are skipped.

  python run_grid.py --seeds 42                 # first pass
  python run_grid.py --seeds 42 1042 2042       # full study (adds the other two)
"""
import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

MODELS = ["Ours_GST", "GST_predictor_rand"]  # second one is your CrowdNav++ run
CONDITIONS = {
    "clean": [],
    "miss10": ["--miss", "0.1"], "miss20": ["--miss", "0.2"], "miss30": ["--miss", "0.3"],
    "noise10": ["--noise", "0.1"], "noise20": ["--noise", "0.2"],
    "delay1": ["--delay", "1"], "delay2": ["--delay", "2"],
}
PATTERN = re.compile(
    r"Testing success rate: ([\d.]+), collision rate: ([\d.]+), timeout rate: ([\d.]+), "
    r"nav time: ([\d.]+), path length: ([\d.]+), average intrusion ratio: ([\d.]+)%")
FIELDS = ["model", "condition", "tracker", "seed", "episodes", "success", "collision",
          "timeout", "nav_time_s", "path_m", "intrusion_pct"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--episodes", type=int, default=250)
    a = ap.parse_args()
    out = Path("sensing_results")
    out.mkdir(exist_ok=True)
    rows = []
    for seed in a.seeds:
        for model in MODELS:
            for name, flags in CONDITIONS.items():
                for track in (False, True):
                    tag = f"{model}_{name}_{'kf' if track else 'raw'}_s{seed}_e{a.episodes}"
                    log = out / f"{tag}.txt"
                    text = log.read_text(errors="ignore") if log.exists() else ""
                    if not PATTERN.search(text):
                        cmd = [sys.executable, "-u", "run_sensing.py", "--model", model,
                               "--seed", str(seed), "--episodes", str(a.episodes), *flags]
                        if track:
                            cmd.append("--track")
                        print("running", tag, flush=True)
                        with log.open("w") as f:
                            code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
                        text = log.read_text(errors="ignore")
                        if code or not PATTERN.search(text):
                            sys.exit(f"{tag} failed, see {log}")
                    values = PATTERN.findall(text)[-1]
                    rows.append(dict(zip(FIELDS, [model, name, int(track), seed, a.episodes, *values])))
                    with (out / "summary.csv").open("w", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=FIELDS)
                        writer.writeheader()
                        writer.writerows(rows)
    print("done:", out / "summary.csv")


if __name__ == "__main__":
    main()
