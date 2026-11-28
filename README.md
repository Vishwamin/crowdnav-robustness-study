# Crowd-size robustness of GenSafeNav: a reproduction and small extension

This repository reproduces the in-distribution results of a published crowd-navigation paper and tests how its released policies behave when (1) the crowd is smaller or larger than in training, and (2) the robot's sensing of people is imperfect.

**This is a reproduction and a small evaluation study, not a new method.** All credit for the method, code and pretrained models goes to the authors. This repo contains no code or weights copied from the original project, only my evaluation logs, results and scripts.

- Paper: *Towards Generalizable Safety in Crowd Navigation via Conformal Uncertainty Handling* (Yao, Zhang, Xia, Roy-Chowdhury, Li), CoRL 2025 ([arXiv:2508.05634](https://arxiv.org/abs/2508.05634))
- Original code: https://github.com/tasl-lab/GenSafeNav

## Sensing-error study (new)
Missed detections, position noise and delay, with and without a Kalman filter; 96 runs, 24,000 episodes. With 10 cm of position noise, the success rate of "Ours" fell from 96.7% to 51.1%; a Kalman filter with idealised data association recovered it to 76.9%. Simulation only. Full results, code and limitations: [`sensing/`](sensing/README.md).

![Success rate against sensing error](sensing/results/success_vs_error.png)

## What I did
1. Set up the authors' code on my own machine (WSL2 Ubuntu 22.04, RTX 3050 4 GB, PyTorch 2.3.1 + CUDA 12.1) and built the ORCA dependency (Python-RVO2).
2. Evaluated the four released policies (Ours, CrowdNav++, ORCA, Social Force) in the paper's default setting: 20 pedestrians, 250 test episodes each.
3. Re-evaluated three of them (Ours, CrowdNav++, ORCA) with 10 and 30 pedestrians. The policies were trained with 20, so this is a distribution shift that the paper does not test.

## Reproduction of the paper's in-distribution results (20 pedestrians)
Success / collision / timeout rate, paper (Table 1) versus mine (250 episodes):

| Method | Success (paper / mine) | Collision (paper / mine) | Timeout (paper / mine) |
|---|---|---|---|
| Ours (GST) | 96.93% / 96.8% | 2.93% / 3.2% | 0.13% / 0.0% |
| CrowdNav++ | 86.11% / 86.0% | 13.81% / 14.0% | 0.00% / 0.0% |
| ORCA | 67.84% / 68.8% | 27.52% / 26.4% | 4.64% / 4.8% |
| Social Force | 15.60% / 12.8% | 21.44% / 26.0% | 62.96% / 61.2% |

The numbers are close; the largest gap (Social Force collisions) is within what 250 episodes of sampling noise allows.

## Crowd-size sweep (my extension)
Success rate over 250 episodes per cell:

| Pedestrians | Ours | CrowdNav++ | ORCA |
|---|---|---|---|
| 10 | 99.6% | 96.8% | 90.4% |
| 20 (trained on) | 96.8% | 86.0% | 68.8% |
| 30 | 90.4% | 71.6% | 36.0% |

Collision rate at 30 pedestrians: Ours 9.2%, CrowdNav++ 28.0%, ORCA 54.0%.

![Crowd-size sweep](results/crowd_size_sweep.png)

All three policies degrade as the crowd grows, but the uncertainty-aware policy degrades more slowly (success drops 9.2 points from 10 to 30 pedestrians, versus 25.2 for CrowdNav++ and 54.4 for ORCA). Collision-count differences between Ours and CrowdNav++ are statistically significant at 20 and 30 pedestrians (Fisher exact test, p < 0.0001) and borderline at 10 (p ~ 0.04). Raw numbers: `results/summary.csv`.

## Limitations
- One checkpoint per method and one scenario seed, 250 episodes per cell. Results describe these specific released policies, not the methods in general.
- The seeds were not the same across methods: the saved settings use 42 for Ours and 425 for CrowdNav++, ORCA and Social Force, so they were evaluated on different scenarios.
- ORCA and Social Force are given the simulator's true current and future pedestrian positions in this code, while the learned policies are not. Their comparison with the learned policies is therefore not like for like.
- Ours and CrowdNav++ were trained separately, so part of the gap may come from training randomness and not only from the uncertainty input. The paper's own ablations address that more cleanly; I did not run them.
- Crowd size is not one of the paper's own out-of-distribution tests, and changing it also changes crowd congestion, not just the count.
- Simulation only. No real-robot experiments.

## Reproducing
1. Clone the original repo and follow its setup (or the steps below), then build `Python-RVO2`.
2. Evaluate a model with `python test.py` (set `MODEL_NAME` at the top of `test.py` to choose the model folder).
3. For other crowd sizes, copy the model folder, change `sim.human_num` in the copy's `configs/config.py`, delete the copy's `test/` folder, and point a copy of `test.py` at it:
   ```bash
   cp -r trained_models/Ours_GST trained_models/Ours_GST_n30
   rm -rf trained_models/Ours_GST_n30/test
   sed -i "s/sim.human_num = 20/sim.human_num = 30/" trained_models/Ours_GST_n30/configs/config.py
   sed 's|^MODEL_NAME *=.*|MODEL_NAME = "Ours_GST_n30"|' test.py > test_n30.py
   python -u test_n30.py 2>&1 | tee ours_n30.txt
   ```
4. Put the logs in `logs/` named `<method>_n<pedestrians>.txt` (`ours`, `crowdnavpp`, `orca`, `socialforce`) and run `pip install -r requirements.txt && python plot_sweep.py`.

`logs/` contains the full evaluation output of every run reported above.

## Citation
```
@inproceedings{yao2025towards,
    title={Towards Generalizable Safety in Crowd Navigation via Conformal Uncertainty Handling},
    author={Yao, Jianpeng and Zhang, Xiaopan and Xia, Yu and Roy-Chowdhury, Amit K and Li, Jiachen},
    booktitle={Conference on Robot Learning (CoRL)},
    year={2025}
}
```
