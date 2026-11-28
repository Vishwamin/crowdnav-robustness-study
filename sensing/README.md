# Sensing errors in crowd navigation

How do two pretrained GenSafeNav policies degrade with missed detections, position
noise and delay, and how much does a simple Kalman filter recover?

**Setup:** policies `Ours_GST` and `GST_predictor_rand` (CrowdNav++), checkpoint
05207, 20 pedestrians, 8 sensing conditions, filter off and on, 3 scenario seeds
(42, 1042, 2042), 250 episodes each: 96 runs, 24,000 episodes. Both policies see
the same scenarios. Code written against tasl-lab/GenSafeNav commit 01baf92.

## Results: success rate (%), mean of three seeds

| Condition | Ours | Ours + filter | CrowdNav++ | CrowdNav++ + filter |
|---|---|---|---|---|
| Clean | 96.7 | 96.7 | 89.7 | 88.1 |
| Miss 10% | 85.9 | 96.0 | 66.5 | 85.5 |
| Miss 20% | 71.1 | 95.2 | 50.1 | 84.9 |
| Miss 30% | 57.3 | 91.2 | 38.4 | 84.0 |
| Noise 10 cm | 51.1 | 76.9 | 38.7 | 53.9 |
| Noise 20 cm | 32.0 | 46.7 | 22.0 | 32.4 |
| Delay 0.25 s | 96.9 | 96.0 | 81.5 | 84.7 |
| Delay 0.5 s | 93.2 | 89.9 | 67.2 | 79.9 |

![Success rate against error level](results/success_vs_error.png)

Error bars are the standard deviation over the three scenario seeds.

- Missed detections and position noise reduce success for both policies.
- The filter recovers much of that loss; noise remains a serious problem.
- At 0.25 s delay CrowdNav++ loses success and Ours shows no clear change.
- The filter helps CrowdNav++ at 0.5 s delay. Its small negative effect on Ours
  under delay did not survive correction for multiple tests.

Statistics: exact McNemar tests on the same scenarios with Holm correction
(`results/paired_tests.csv`). They cover scenario sampling only, not retraining
or real-world transfer.

## How the errors work
- Order: delay, missed detections, position noise, then tracker.
- Errors apply before the trajectory predictor. Collisions and intrusions are
  scored on true positions.
- The authors' uncertainty code matches predictions to people using true positions
  with a 0.1 m cutoff. For that call only, each person is shifted by the sensing
  error so noise does not silently remove the uncertainty signal.
- The authors' files are not edited; methods are wrapped at run time.

## Limitations
- The tracker knows which detection belongs to which person, and knows the delay.
  Its recovery is therefore probably optimistic.
- Misses are independent at each step; real occlusions come in bursts.
- Tracker settings are fixed, not tuned for each noise level.
- Online uncertainty calibration still learns from true positions, as in the
  authors' code. This may favour "Ours" under noise.
- The robot's own position is exact.
- One trained checkpoint per policy; the two were trained separately.
- Simulation only.
- ORCA and Social Force are left out: in this code they receive the simulator's
  true current and future positions, so these errors would not reach them.

## Run it
Copy the `.py` files into your GenSafeNav folder (the one with `test.py`), with
both model folders in `trained_models/`.

    pytest test_sensing.py
    python -u run_sensing.py --model Ours_GST --episodes 50 --original | tee check_original.txt
    python -u run_sensing.py --model Ours_GST --episodes 50 | tee check_hooked.txt
    grep "Testing success" check_original.txt check_hooked.txt   # must match
    python run_grid.py --seeds 42 1042 2042                      # skips finished runs

The full grid takes several hours per seed on an RTX 3050 laptop GPU.

## Reproduce the figure and tests
Unzip `logs.zip`, then:

    python plot_results.py results/summary_all_seeds.csv
    python paired_tests.py sensing_results

## Note on authorship
The sensing and analysis code was written with help from an AI assistant (Claude).
I ran the experiments.
