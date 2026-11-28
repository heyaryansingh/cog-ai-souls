# Realism gap and the move to the real game (Nov 28)

Aryan watched the first rendered fight (results/video_margit, honest reactive Margit, a win) and judged it
"nothing like a real souls game". He is right. The MuJoCo arena got the *rules* close (frame data, i-frames,
stance, hitstun), but not the *thing itself*.

## Gap list (worst first)
1. The boss is not the boss: a scaled human actor replaying CMU mocap clips. Real Margit has authored
   animations (delayed cane overheads, golden dagger throws, holy hammer, leaps, long tracked combos, phase-2
   kit). Cannot be closed by patching: any reconstruction from footage is a guess.
2. Boss AI: real bosses track the player during wind-ups (turn mid-swing), chain 3-5 hit strings with
   delays, have hyperarmor, AoE, and phase changes.
3. Player movement: ours slides on a plane in 8 directions. Real: analog movement, run/sprint, jump, rolls
   with momentum and root motion, turn rate, lock-on camera.
4. Player kit: jump attacks, weapon arts, parry, items, spirit ashes are missing.
5. Arena: infinite dark plane vs Margit's walled courtyard with fog gate (walls shape spacing and camera).
6. Visuals: capsules, no textures/effects.

## Existing real-game environments
| env | game | interface | status | baseline |
|---|---|---|---|---|
| SoulsGym (github.com/amacati/SoulsGym, MIT) | DS3 (Iudex, Vordt); Elden Ring game interface (no boss env yet; Margit on roadmap) | memory read/write: positions, HP, SP, boss animation id + duration, camera, lock-on; game paused between 0.1 s steps; speed hack (1-3x) | active (commit Nov 25 2026) | Iudex 45% wins |
| DSLE (github.com/ConnAALL/dsle, arXiv 2608.09902) | Dark Souls Remastered, 22 bosses | Docker + Wine on Linux with NVIDIA GPU; pixels to the policy, memory for reward | new | PPO/DQN <=0.33% on Asylum Demon; expert script 63%; nothing beats the other 4 DSLE-5 bosses |
| EldenRL, Elden_Bot, CEU thesis 2025 | Elden Ring | screen capture + key presses, real time | hobby | no boss kill reported |

## Recommendation
SoulsGym on Aryan's Windows laptop. (1) DS3 Iudex Gundyr, which is implemented and has a published 45%
baseline; (2) implement Margit on SoulsGym's Elden Ring interface (boss pointers from the ER cheat table in
the repo, `ce_tables/ER_TGA.CT`) for the real target.

Why it fits our agent: the game pauses between steps, so the planner has unbounded think time per 0.1 s
step (a human-like reaction budget can be imposed explicitly); the boss animation id is exactly the move
label our Bayesian recogniser infers, so the ToM boss model (counts over (previous move, distance, my
action class)) carries over directly; and our agent learns from a handful of fights, which suits real-time
data (a fight is 1-3 minutes; RL baselines need tens of hours).

What changes architecturally: imagination can no longer clone the simulator. The planner must imagine in a
model learned from logged fights: (a) the boss mind model (animation transition counts, H2), (b) per
animation timing/hit models (when, at what distance and angle the hit lands: learned from logged HP drops),
(c) player kinematics per action (from logged poses). That is the "learned hit model" item already on the
agenda, now mandatory.

Honest-perception option: SoulsGym also has an image observation mode; the memory-state mode is the
"ground truth" ablation, and pixels (or animation id with added latency/noise) the honest one.

Blocking on Aryan: which game he owns (DS3 / Elden Ring) and the choice of setup.
