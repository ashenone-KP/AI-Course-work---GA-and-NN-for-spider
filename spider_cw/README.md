# Spider gait GA and neural network (M33174), version 2

A genetic algorithm, written in Python, that evolves a walking gait for the Webots 8-leg spider (`Spider_world_demo/protos/SpiderOctopod.proto`). Every candidate gait is walked in Webots physics with **self-collision on**, and its score comes from what actually happened: body motion, plus each leg's real foot lift and sliding. Every leg makes the same step (shared motion), and only the direction each hip points differs. In the push-pull variant the hind legs' knees run half a cycle behind the front ones, so the front legs pull and the hind legs push. While it trains, Webots replays the best gait of each generation in real time, so you can watch evolution make progress.

Version 1 scored gaits on a no-physics model of the lecturer's MATLAB spider. That code is in `../archive/spider_cw_v1`, and what was learned from it is in `docs/design.txt`.

## Run it
1. **Train:** open `../Spider_world_demo/worlds/spider_world_1.wbt` in Webots and press play.
   - The robot's controller is `ga_trainer`, with `selfCollision TRUE` and `controllerArgs ["pop=40" "gens=100" "seed=0" "encoding=pushpi" "name=live"]`. These settings reproduce `pi0`, because the physics is repeatable.
   - The on-screen label shows the generation and "evaluating i/40". After each generation the best gait is replayed in real time.
   - Everything is saved to `outputs/<name>/` after every generation, so stopping early loses nothing.
   - The other options (`encoding=shared|pushpi|pushpull|steer|legs|foot`, `pitch=0` to drop the tilt rule, `tilt=<rad>` for how much tilt is free, `start=<run>` to refine a saved gait, `slip=<weight>`, `period`, `cycles`, `show=0` for headless) are listed at the top of `controllers/ga_trainer/ga_trainer.py`.
   - **Best gait so far:** `encoding=footwide`: the GA tunes spider-like foot paths and the Part 2 per-leg network turns them into joint angles. `["encoding=footwide" "pop=40" "gens=50" "cycles=4" "mrate=0.2" "tilt=0.14" "seed=2" "name=footwide_s2"]` reproduces it.
2. **Check each leg:** set `controllerArgs ["measure=pi0" "cycles=4"]`. It walks that run's best gait and prints, per leg, the foot lift, time on the floor, slide distance and whether the leg steps.
3. **Plots:**
   ```bash
   python -m part1_ga.plots outputs/pi0
   ```
4. **Replay:** set the controller to `gait_player` with `controllerArgs ["pi0"]` (or `["shared1"]`). It prints the distance walked after every cycle.
   - Add `"straight"` (e.g. `["nn_speed_0.300" "2.0" "straight"]`) to turn on heading feedback, which keeps the robot on the line it starts on.
   - Open loop, every gait slowly curves; the network's gaits curve up to 20° in 40 s. The feedback works through the steer gene's mechanism (one side's hips swing a little more).
   - After 20 cycles the network gaits end within 0.05 m of the line, against up to 1.05 m without feedback.
5. **Headless:**
   ```bash
   webots.exe --batch --mode=fast --stdout --stderr --minimize --no-rendering <world>
   ```
   With `show=0` the trainer closes Webots when it's done.

Self-checks (run from this folder): `python -m part1_ga.gait`, `python -m part1_ga.body`, `python -m part1_ga.ga` and `python -m part1_ga.plots`. In Webots: `controllerArgs ["selftest=1"]` checks that physics is repeatable.

Install everything with `python -m pip install -r ../requirements.txt` (numpy, matplotlib, pillow, and torch for the PyTorch comparison). Webots must run the controllers with a Python that has numpy (here `python` on PATH is Python 3.13). If the trainer fails with `No module named numpy`, either:
- set Webots → Tools → Preferences → Python command to that Python's `python.exe`; or
- run `pip install numpy` for the Python that Webots uses.

## Files
| File | What it does |
|---|---|
| `part1_ga/gait.py` | chromosome → 300 × 24 Webots motor angles (legs L1..L4, R4..R1 × hip, thigh, knee). Shared motion (11 genes), push-pull (12) or per-leg (26 genes); alternating tetrapod timing |
| `part1_ga/ga.py` | generic real-valued GA: tournament/roulette, uniform/two-point/blend crossover, adaptive Gaussian mutation, elitism; validated on test functions |
| `part1_ga/body.py` | Webots spider geometry: forward kinematics, self-collision pre-check, 3D pose plot |
| `part1_ga/plots.py` | fitness, components, mutation σ, pose snapshots, joint angles, footfall diagram, GIF |
| `part1_ga/operator_experiments.py` | runs the GA operator comparisons headless in Webots (several at a time) and summarises them |
| `../Spider_world_demo/controllers/ga_trainer/` | the GA running in Webots: physics fitness, per-leg measurement, live replay, saving |
| `../Spider_world_demo/controllers/gait_player/` | plays a saved gait |
| `docs/design.txt` | encoding, fitness, GA and visualisation choices, with the evidence behind each |
| `docs/build_guide.md` | both parts as a recipe: every choice, the current best setup and the exact formulas, enough to re-implement them by hand |
| `docs/decisions.md` | every decision in the project, why it was made and what it changed, with numbers |
| `docs/defence_guide.md` | the whole project as one story for the viva: rubric map, key numbers, likely questions with answers, demo commands |
| `docs/ik_comparison.md` | option E: whole-body vs per-leg IK network, the full-range model, and the foot-path gaits |
| `part2_nn/ik/` | option E: IK data, training, plots, PyTorch comparison, `gait_test.py` (real gaits through the networks), `foot_gait.py` (spider foot paths → gaits; the `foot`/`footwide` decoder) |

## Outputs (`outputs/<name>/`)
| File | Content |
|---|---|
| `best_gait.csv` | header row of the 24 motor names, then 300 rows of motor angles (rad) |
| `best_chrom.json` | the best chromosome, its score and measurements, and the run options |
| `history.json` | per generation: best/mean/worst score, σ, the best chromosome and its measurements |
| `*.png`, `gait.gif` | written by `part1_ga.plots` |

## Results
**Best gait overall:** `footwide_s2`. The GA tunes spider-like foot paths and the Part 2 per-leg IK network turns them into joint angles. It walks **6.55 m in 4 cycles** (pi0: 2.05 m) with 2.46 m of foot sliding (pi0: 7.75 m), and 33.3 m in 40 s within 1° of its heading. Details are below and in `docs/design.txt` §8; every decision that led here is in `docs/decisions.md`.

The joint-sine runs below were headless: population 40, 100 generations, 3 seeds per configuration. Distances are measured over 4 cycles (8 s). No run fell over or self-collided.

The two reference joint-sine gaits:

| run | how | forward | body tilt | foot sliding |
|---|---|---|---|---|
| **pi0** | push-pull, tilt rule on | **2.05 m** | 3.4° | 7.7 m |
| **shared1** | shared motion, no tilt rule | **2.48 m** | 12° nose-down | 4.7 m |

- `pi0` is the best walk with a level body.
- `shared1` is the fastest, but leans forward.
- With the same tilt rule, the best plain shared gait (`tilt1`) reached 1.34 m.
- **`ref10_2`:** `pi0` refined with a heavier sliding penalty (`start=pi0 slip=1.0`). It slides 36% less (4.9 m against 7.7 m) for 5% less speed (1.94 m).

The table of all 8 configurations is in `docs/design.txt` §6:
- shared, push-pull (π forced or free gene), per-leg;
- with and without the tilt rule.

Every run is kept in `outputs/`.

**GA operator experiments in physics** (`python -m part1_ga.operator_experiments run`, then `summarise`; results in `outputs/operators/`, discussion in `docs/design.txt` §4). These compare selection, crossover, mutation and population size, 3 seeds each:
- tournament beats roulette;
- blend crossover beats two-point;
- a mutation rate of 0.2 beats 0.05 and 0.01 for this 12-gene encoding;
- population 80 beats 40, which beats 20.

**Walking straight** (`docs/design.txt` §7; plot: `outputs/gait_paths.png`). Over 20 cycles (40 s) most gaits curve, for example `ref10_2` turns 29° and the best operator run 64°.
- **Why the GA missed it:** a gait is scored over 2 cycles, where the curve costs almost nothing.
- **Steer gene:** `encoding=steer` (13 genes) makes one side's hips swing a little more, so a gait can correct its curve.
- **The trap:** re-evolving the speed family over 4 cycles only found gaits whose start-up wobble ends straight at cycle 4.
- **Tuning:** a line search on the steer gene alone (`tune=<run>`) against the steady turn rate made them straight. Turning radius went from 17–180 m to 66 m–6 km.
- **Heading feedback:** `gait_player` with `"straight"` keeps any gait within 5 cm of its line, except the best operator run, which curves harder than the steer gene can correct.

**Foot-path gaits: GA + IK network** (`docs/design.txt` §8). `encoding=foot` evolves 7 foot-path settings (stride, lift, time on the ground, ground height, reach, spread, back-to-front ripple), and Part 2's per-leg IK network turns them into joint angles.
- `foot_t14_s1` walks **4.10 m in 4 cycles** with 3.3 m of foot sliding and a level body, against pi0's 2.05 m and 7.75 m.
- Over 20 cycles it walks 20.3 m, heading within 2°.
- Two seeds found nearly the same genes, including a spider-like back-to-front ripple.
- **Wider bounds** (`encoding=footwide`), widened only as far as the IK network stays accurate: `footwide_s2` walks **6.55 m in 4 cycles** with 2.5 m of sliding, and 33.3 m over 20 cycles within 1° of its heading.
- **Keep `part2_nn/ik/` and `part2_nn/ik/ik_leg_model.npz` in this repo, unchanged.** A `foot`/`footwide` chromosome is decoded through them (`gait.decode` → `foot_gait.decode`). Without them those runs can't be decoded, plotted or replayed. If the per-leg network is retrained here, the saved foot chromosomes decode to different gaits from the ones that were scored. The other encodings (`shared`, `pushpi`, `steer`, `legs`) don't need Part 2. The standalone Part 2 lives in a separate repo.

Known weaknesses (`docs/design.txt` §9):
- Results vary a lot by seed.
- `pi0` slides a lot, and `shared1` leans.
- Open loop, most gaits curve over long walks.

## Part 2: neural network (`part2_nn/`)
A network written from scratch in numpy (`part2_nn/nn.py`): forward and backward passes, MSE loss, SGD with momentum, Adam, mini-batches, early stopping, weight decay, save/load and a gradient check. Its main job is option A:
- **Input:** `[sin φ, cos φ, speed]`, i.e. where the spider is in its step cycle plus how fast to walk.
- **Output:** the 24 motor angles.
- **Training data:** a family of 9 GA gaits at different speeds. They were evolved with the trainer's `target=` mode, refined from `ref10_2`, and then made straight (`straight0xx_tuned`). One whole speed is held out as the test.

```bash
python -m part2_nn.train_speed      # experiments + final model -> part2_nn/models/speed_model.npz
python -m part2_nn.predict 0.30     # a gait for 0.30 m per cycle -> outputs/nn_speed_0.300/best_gait.csv
python -m part2_nn.nn_plots         # loss curves, learning-rate sweep, predicted vs target, poses
python -m part2_nn.compare_pytorch  # the same network in PyTorch (needs torch)
```

**Results** (`docs/nn_design.txt` covers every item the spec requires):
- **Speed control:** network gaits walk in Webots within 1–2% of the requested speed, except 6–7% at 0.117 and 0.300 m per cycle.
- **Joint angles:** on the held-out speed they are 1.86° RMSE from the GA gait, slightly better than simply blending the two nearest gaits (1.90°).
- **Walking straight:** open loop the network's gaits still curve, up to 18° in 40 s, because their joint error is as large as the steer correction. With the player's heading feedback, every one ends within 5 cm of its line at the same speed.
- **Three rounds,** all kept for comparison:
  1. 5 curved training speeds: 3.5° error.
  2. 3 more speeds in the gap around the test speed: 1.14°, but the gaits curved like their training data.
  3. The same 8 speeds made straight (final): 1.86°.
- **Against PyTorch:** gradients agree to 6×10⁻¹⁷, and both reach the same final loss (1.634255×10⁻⁴).

**Option E (inverse kinematics)**, `part2_nn/ik/`, is the teammate's work (their brief: `docs/nn_teammate_prompt.md`). Full comparison: `docs/ik_comparison.md`.
- **Two networks** map foot positions to joint angles: whole-body (24 → 24) and per-leg (3 → 3, shared by all legs).
- **The per-leg network wins:** 0.50 cm against 3.67 cm on random test poses. Rebuilding real GA gaits, it misses by 2.8 cm against 6.9 cm, and its rebuilt gaits keep 101% of the GA distance against 89%.
- **A third model** is trained on the full motor range (`train --leg-motor`). It fixes poses outside the original range but is less precise inside it.
- **Spider gaits:** `part2_nn/ik/foot_gait.py` writes spider-like foot paths and the per-leg network turns them into a walk. With the GA tuning those paths (above), this is the best gait in the project.
