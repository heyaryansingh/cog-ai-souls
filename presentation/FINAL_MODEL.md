# Final model: final_b (frozen Dec 10, 2026)

Checkpoint: `results/souls_sim/final_b.pt` (research branch, commit 890f5aa; evals at cf3b3be and f84c01c).
Size: 1,054,910 parameters. Mode presented: **network alone** (argmax actions). The planner ("hybrid") adds +7 points on the
research eval bosses with a paired CI that spans 0, so it is reported as an option, not as the model.

## How to run it

```
export PYTHONPATH=$PWD READ_OBS=1 READ_BAYES=1 V3_OFF=balance,longfight COUNTER_X=2.0
python scripts/souls_reader_eval.py --mode instinct --ckpt results/souls_sim/final_b.pt --rules v3 --diff 0.8 \
       --n 48 --fights 8 --ids0 1005000 --seed 11 --dump eval.json
```

* `--ids0 1005000` = 48 fresh bosses never used in any earlier eval. `--ids0 1000500` = the research eval bosses.
* `--mode hybrid --particles 4` = network + planner.
* Perception tests (added in this review, default off, sim.py `_perceived`): `PERC_LAG` (frames of extra delay before a
  swing is noticed), `PERC_SD` (per-swing timing error SD, frames), `MOVE_ERR` (chance the move is misrecognised),
  `READ_ZERO=1` (all reader inputs zeroed), `BAYES_ZERO=1` (Bayesian inputs zeroed).

## Environment (SoulsSim v3)

30 FPS, 3 frames per decision, 54 actions (9 directions x 6 buttons: none, roll, light, heavy, guard, heal), 0.2 s from
press to body, 100 HP, 4 flasks of 45 HP, boss damage 14-34 x difficulty, difficulty 0.8 for all reported numbers.
Rules off: `balance,longfight`. Counter-hit damage x2 (`COUNTER_X=2.0`).

## Observation (58)

49 game-state numbers (distance, boss facing and velocity, an 8-number boss pose, boss attacking/broken flags, boss HP,
own HP/stamina/flasks, own state, walls, clock, presses still in flight) + 7 reader features (hand-coded BossReader:
move seen?, times seen, wind-up length, shortest/longest delayed release, frames into this segment, implied time to hit)
+ 2 Bayesian features (E[time to hit | time elapsed] and its SD from a population prior over 4096 bosses,
Griffiths and Tenenbaum 2006). The reader is kept across fights of the same boss.

## Network

Encoder Linear(58,256)-SiLU-Linear(256,256)-SiLU -> GRUCell(256) -> projection of [z, h] to 256 + LayerNorm = latent l.
Heads on l: policy (54 logits), value, boss-timing heads (time to active, 5-way swing phase), world model (residual
latent dynamics with a 64-d action embedding, reward head).

## Training (lineage and recipe)

r_d06 -> r_d06b -> dr_base -> dc_c20 -> op_bc_rc -> pn_15 -> pn_d07 -> READ_OBS A/B (30M at 0.7) -> final_b (40M).
final_b: auto curriculum from difficulty 0.7, raised to 0.75 at 6.55M steps and 0.8 at 9.83M (train win > auto_thr).
PPO (1024 envs x 64 steps, gamma 0.995, lambda 0.95, clip 0.2, entropy 0.01, lr 3e-4, 3 epochs, 4 minibatches) +
boss-timing losses on privileged targets + 5-step world-model unroll. Reward: 20 x boss HP fraction removed, -0.04 per HP
lost, +10 win, -6 loss, -10 timeout, -0.008 per step. Shaping: counter-hit x2, HIT_W 0.05, DODGE_R 0.5, ROLL_C 0.02,
--punish 1.5, --style 0.03 (footage style bonus). Teachers (training only, privileged): opening attack timing (open_bc)
and late-roll dodge timing (dodge_bc).
**Not recorded:** the exact final_b command line and seed (the research log does not store flags). final_a is the same
recipe where the curriculum never fired (stayed at 0.7).

## Scripted vs learned

* Learned: every action the network takes, including all dodging (no hand reflex in final_b).
* Hand-coded: the BossReader (it measures swing timing from the true phase changes, frame-exact) and the Bayesian prior
  (fit from the same boss generator used for testing).
* Training-only privileged signals: boss-timing targets and the two teachers.
* Earlier videos (v6-v9) used a scripted dodge reflex or an untrained search agent; the videos in this package do not.

## Headline numbers (diff 0.8, argmax)

| Setting | Win (95% CI over bosses) |
|---|---|
| final_b, 48 fresh bosses x 8 fights | 0.57 (0.47-0.67) |
| final_b, research eval bosses x 8 fights | 0.64 (0.53-0.74) |
| final_b + planner, research eval bosses | 0.71 (0.61-0.81) |
| final_a, research eval bosses | 0.03 |
| fight-to-fight learning (late minus early, fresh) | +0.5 points (-7 to +8) |
| 0.1 s extra perception delay, no retraining | 0.15 |
