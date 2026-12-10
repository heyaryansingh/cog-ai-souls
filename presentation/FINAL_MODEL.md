# Final model: final_c (frozen Dec 10, 2026)

Checkpoint: `results/souls_sim/final_c.pt` (branch `claude/project-thread-2k7wlv`). Same architecture and inputs as the
research checkpoint `final_b` (1,054,910 parameters), fine-tuned for 6M steps with delayed, noisy perception.
Mode presented: **network alone**, argmax actions, evaluated with the perception it was trained with.

Why not final_b: final_b reads the boss's swing timing frame-exactly from the simulator. With 0.1 s of extra perception
delay it wins 8% of fresh bosses. final_c wins 77% with that delay and 77% without it.

## How to run it

```
export PYTHONPATH=$PWD READ_OBS=1 READ_BAYES=1 V3_OFF=balance,longfight COUNTER_X=2.0 PERC_LAG=3 PERC_SD=2
python scripts/souls_reader_eval.py --mode instinct --ckpt results/souls_sim/final_c.pt --rules v3 --diff 0.8 \
       --n 48 --fights 4 --ids0 1005000 --seed 11 --dump eval.json
```

* `--ids0 1005000` = 48 fresh bosses never used in any earlier eval. `--ids0 1000500` = the research eval bosses.
* Perception knobs (added in this review, sim.py `_perceived`, default off): `PERC_LAG` (frames of extra delay before a
  swing is noticed; 3 = 0.1 s), `PERC_SD` (per-swing timing error SD in frames), `MOVE_ERR` (chance the move is
  misrecognised), `READ_ZERO=1` (all reader inputs zeroed), `BAYES_ZERO=1` (Bayesian inputs zeroed).

## How it was trained

```
export READ_OBS=1 READ_BAYES=1 V3_OFF=balance,longfight COUNTER_X=2.0 PERC_LAG=3 PERC_SD=2
python -m souls_sim.planner --rules v3 --diff 0.8 --envs 1024 --rollout 64 --steps 6000000 --eval_every 10 \
       --threads 2 --style 0.03 --punish 1.5 --seed 7 --init results/souls_sim/final_b.pt \
       --out results/souls_sim/final_c.pt --log results/souls_sim/final_c.jsonl
```

Control (`results/souls_sim/ctrl_c.pt`): the identical command without `PERC_LAG`/`PERC_SD`. No teachers and no
HIT_W / DODGE_R / ROLL_C shaping in this stage. CPU, about 36 minutes.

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

## Training of final_b (lineage and recipe)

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
* Hand-coded: the BossReader (it measures swing timing from the true phase changes, frame-exact; final_c sees it
  delayed and noisy, but segment lengths and move identity are still exact) and the Bayesian prior (fit from the same
  boss generator used for testing).
* Training-only privileged signals: boss-timing targets (all stages) and the two teachers (final_b's lineage, not the final_c fine-tune).
* Earlier videos (v6-v9) used a scripted dodge reflex or an untrained search agent; the videos in this package are final_c alone with the 0.1 s delay. final_b versions are kept in videos/final_b_earlier.

## Headline numbers (diff 0.8, argmax, 48 fresh bosses, 95% CI over bosses)

| Model | No extra delay | 0.1 s delay + 2-frame noise | 0.2 s delay + noise |
|---|---|---|---|
| **final_c** | 0.77 (0.67-0.87) | **0.77 (0.66-0.88)** | 0.15 (0.07-0.22) |
| control fine-tune | 0.86 (0.78-0.93) | 0.17 (0.10-0.27) | 0.03 (0.00-0.08) |
| final_b | 0.57 (0.45-0.68) | 0.08 (0.04-0.12) | 0.03 (0.00-0.07) |

Paired: final_c minus control under 0.1 s delay +0.60 (0.49-0.70); without delay -0.09 (-0.16 to -0.03).
Also: final_b on the research eval bosses 0.64 (0.53-0.74), with the planner 0.71 (0.61-0.81); final_a 0.03.
Across fights (final_c, 0.1 s delay, 48 bosses x 4 runs, seeds 21-24, `KEEP_READER=0` wipes the move memory): fight 1 0.77; fights 2-4 0.80 with memory kept, 0.76 wiped; kept minus wiped +0.047 (0.016-0.082). One-time gain from remembered move timings, no new strategy (weights frozen). Research run: final_b +0.10 the same way. The old one-run eval (final_b late minus early +0.5 points) was too noisy to show it. Stats: `presentation/xfight_stats.py`.
Swings (48 bosses, 0.1 s delay): final_c rolls through 0.87, is hit by 0.09. Style: 0.03 attacks per opening (human
0.61), 97% of openings unused, 78% of damage during the boss's strike.
