# Engine comparison for a realistic souls-like training arena (Nov 28)

## Claims table after the variant bug (updated Dec 3)

Before Dec 3, every boss variant id of 9000 or above loaded the base boss (see ERRATUM near the end). Variants now carry
a fingerprint (`var_fp`) in every observation and results row, `tests/test_variants.py` checks that ids from each range
give distinct movesets, and unknown special ids raise instead of falling back. "Event-labelled" below means the
buttons come from game-state events (a roll or swing starts) and the direction from a learned IDM. A real video would
need an event detector on keypoints for the buttons.

| result | status |
|---|---|
| H28 held-out v1-v3 tests (variants 1-99) | stands (real variants); its training mix was ~9% real variants, not 100% |
| H31c gen6 on v1-v3, bodies | stands |
| H31d+ "wide" training (gen7-gen13) | trained on the base boss only; held-out v1-v3 and 9001-9005 tests stand |
| H32 deaths to first win on boss 9 | stands |
| H33-H35 perception / delay results on v1-v3 and boss 9 | stand |
| H36-H37 sample efficiency (planner, DQN, options) | stand where run on a fixed variant < 9000 or on bosses 6/8/9; boss 10 VARMIX runs were mostly base boss |
| H38 / H38b RL² | void (trials never changed the boss; rhythm holds never existed). Rerun needed |
| H39 learning from watching | stands for boss 10 itself, not for new variants (watched and tested on the base boss) |
| H40 (event labels, efference copy, DQfD) | stands for boss 10 itself; on real variants: teacher 35-40%, true-label clone 15-19%, event-labelled 3-10% (H40v2) |
| "unseen variants" wording in H39/H40 | withdrawn; read as "unseen seeds of boss 10" |

Constraint: no licensed Dark Souls III or Elden Ring is available, so the arena has to be built from free,
legitimately licensed tools and assets.

| | Godot 4 (built here) | FightingICE | Unity ML-Agents |
|---|---|---|---|
| licence / setup | MIT engine, one 50 MB binary, runs in the cloud container and on the laptop | open source (Java), built from source here | Editor needs a Unity ID licence; can only be built on the laptop with Aryan signed in |
| genre fit | 3D third-person lock-on melee in a walled arena: what a souls fight is | 2D side-view Street-Fighter-style fighter: no 3D spacing, no lock-on, no rolls through attacks | 3D, any genre (best asset ecosystem: Asset Store, humanoid retargeting) |
| animated models | CC0 KayKit knight + skeleton warriors with rolls, blocks, hit reactions, 1H/2H combos, jump attacks; Quaternius CC0 realistic mannequin library available | fixed sprite characters (ZEN, GARNET, LUD) | any (Mixamo, Asset Store) |
| hitboxes | follow the animated weapon (blade segment vs body capsule), active frames measured from the swing speed in the animation | frame-data boxes (2D) | physics colliders |
| speed | ~5,000 frames/s headless (170x real time), deterministic given a seed | locked to real time: 3 rounds (3 min of play) took 185 s | fast with time scale (not measured: no licence) |
| agent bridge | own JSON/TCP (one line per step), SoulsGym-shaped observations | gRPC (pyftg); needed a Python 3.11 venv (grpcio pin) | mlagents-envs (gRPC) |
| video | engine movie writer, works headless under Xvfb (CPU rendering ~5 frames/s) | screen output | built-in |

## Recommendation: Godot
It is the only one that is both a souls-like 3D fight and fully runnable here without accounts, and it is fast
enough to train (170x real time). FightingICE is the wrong genre and real-time only. Unity would be a reasonable
alternative for visuals, but it needs Aryan's Unity account and the laptop, and offers nothing mechanically
that Godot doesn't.

## Godot arena v1 (godot_arena/main.gd)
Walled circular courtyard with pillars, torches, a fog gate; lock-on third-person camera.
Player (knight, sword and shield): walk/strafe, rolls with i-frames (frames 2-14 of 24), light and heavy
attacks, guard (chip damage, stamina drain, guard break), 4 flasks, hitstun, 10-frame input buffer.
Boss ("Hollow Warden", skeleton warrior at 2.3x scale, two-handed axe): slice, overhead chop, spin, lunging
stab, leaping chop; distance-gated strings with recovery windows; delayed swings (wind-up freezes while
tracking); tracking during wind-ups; heal punishing; walks and runs to close distance; stance break with a
riposte window; phase 2 at half HP.

## First result
The learned-model planner (no simulator, learns the boss online from memory-style observations at 0.1 s steps):
after 3 scouting fights, 4 of the next 8 fights won (log in this doc's commit).

## Known gaps vs a real souls game
Chibi art style of the CC0 KayKit models; no animation blending between clips yet (pops); boss has 5 moves;
no jumping, sprinting or parries; flat floor. Visual upgrade path: Quaternius' realistic mannequin (CC0) for
the player, or Mixamo characters and sword-and-shield packs downloaded on the laptop with an Adobe account.

## G1: learning curve in the Godot arena (Nov 28)
Learned-model planner, 3 seeds x (3 scouting fights + 30 fights), arena commit with 2.0 m body separation and
the over-the-shoulder camera. **89/90 fights won** (30/30, 29/30, 30/30), mean HP left ~52%. Random policy: 0
wins (dies having dealt 20-45% damage). An earlier arena version (1.3 m separation, which let the boss's
close sweeps reach more often) gave 28/60 (`results/godot_lp_s{2,3}_v0.jsonl`).
Reading: the boss is now too easy for this planner: the benchmark is saturated. Next: a harder, more
souls-like boss (more moves incl. delayed and area attacks, faster tracking, punishes rolls), then honest
perception (read the boss's pose instead of being told its move).

## G2: boss v2 "the Unbowed" (Nov 28)
Same planner and protocol against boss v2 (faster tracking, roll reading, shockwaves on chop/leap, whirlwind,
shorter recoveries, 1.6 m reach): **4/90 wins** (1/30, 1/30, 2/30), mean damage dealt ~51%. No learning trend
within 30 fights. The benchmark is no longer saturated.

## G3: two-step plans vs boss v2 (Nov 28)
Planner now scores each of its top 3 first actions with the best of 5 follow-ups (roll back/left/right, guard,
light), so "attack then roll out" is valued as a plan rather than greedily. Same protocol as G2:
**3/90 wins** (0, 2, 1) vs 4/90; mean damage dealt 56.8% vs 50.9% (per seed 58/58/55 vs 49/52/52).
Reading: deeper plans make the agent hit harder but do not keep it alive; wins are flat. The bottleneck is
surviving boss v2's strings, not choosing what to do after an attack.

## G4: risk aversion vs boss v2 (Nov 28)
Death diagnosis (seed 1, 6 fights after scouting): 90% of damage taken came while hugging the boss at ~2 m,
52% in the middle of a light attack and 38% standing idle; slice and chop dealt 81%. Two knobs exposed as env vars:
risk weight on expected damage taken (`LP_RISK`, was 2.5) and the pressure to stay close (`LP_WCLOSE`, was 0.5).
| config | wins / 90 | mean damage dealt |
|---|---|---|
| G3 (risk 2.5, close 0.5) | 3 | 56.8% |
| risk 5, close 0.5 | 6 (4, 1, 1) | 55.4% |
| risk 5, close 0.2 | **12** (7, 3, 2) | 59.4% |
Risk 5 + close 0.2 vs G3: Fisher exact p = 0.03 (one comparison so far; Holm when the sweep finishes).
| risk 8, close 0.2 | 1 | 28.0% (28 timeouts) |
| risk 5, close 0.05 | 3 | 43.6% (15 timeouts) |

Too much caution backfires: at risk 8 or with almost no closing pressure the agent stalls (timeouts) and wins less.
Holm over the 4 configs vs G3: lp2r5c p=0.028 (adj 0.11), lp2r5 p=0.497 (adj 1.00), lp2r8c p=0.621 (adj 1.00), lp2r5c0 p=1.000 (adj 1.00). So risk 5 + close 0.2 is the best setting but the gain is not yet significant after correction; it is now the Godot agent default and is being re-tested on fresh seeds 4-6 against G3.

### G4 confirmation on fresh seeds 4-6: not replicated
| config | seeds 4-6 wins / 90 | damage | pooled seeds 1-6 |
|---|---|---|---|
| G3 (risk 2.5, close 0.5) | 5 (2, 1, 2) | 51.5% | 8/180 |
| risk 5, close 0.2 | 3 (0, 0, 3) | 40.5% | 15/180 |
The 12/90 was seed luck. Default reverted to risk 2.5 / close 0.5. Seed-to-seed spread is large (seed 5: 22% vs 38%
damage), and no setting learns within 30 fights. Reading: knob tuning cannot fix this planner against boss v2; the
next question is whether the boss is reliably beatable at all with this action set (scripted upper bound), and
whether the learned hit table is the bottleneck.

## G5: is boss v2 beatable at all? A scripted oracle expert, and boss v3 "fair-hard" (Nov 29)
`godot_env/script_bot.py`: a rule-based expert told the boss's move, its animation clock and the measured active
windows, deciding every frame (roll ~0.12 s before a swing, roll through shockwaves, punish string-ending swings
with one light, keep ~2.2 m). Against boss v2 it **never wins** (0/24 over 4 variants, best 47% damage).
Hit diagnosis showed two mechanics no timing can beat:
- roll reading triggered on *any* roll within 0.5 s of the swing and then held the swing until the i-frames ended
  (60% of rolls punished, however well timed);
- shockwaves from chop/leap spawn as the swing ends and reach the player after the i-frames of the roll that
  dodged the swing, while that roll still can't be cancelled.
Boss v3 (`boss=3`) keeps v2's speed, tracking, strings, whirlwind and shockwaves but makes them fair, as in a real
souls boss: only *early* (panic) rolls (>0.25 s before the swing) are read, so a well-timed roll beats it; the leap
hits on landing only (last 0.2 s of the measured window, not the whole jump); a roll that is still low clears a wave.
Scripted expert vs v3: **16/24 wins** (4, 4, 5, 3 of 6 per variant), 93-96% damage. So v3 is hard but beatable,
which is what a benchmark boss should be. Next: the learned planner vs v3 (running), and the scripted expert over 30.

### G5 results vs boss v3
| player | wins | damage dealt |
|---|---|---|
| scripted oracle expert, decides every frame | 21/30 | 93% |
| same expert, decides every 2 frames / every 3 frames (0.1 s, the planner's rate) | 18/30 / 12/30 | 90% / 84% |
| learned planner (two-step, risk 2.5) | 7/90 (3, 2, 2) | 64% |
The decision rate costs the expert some wins but not most; the learned planner is the bottleneck.

**Calibration check** (seed 1, 8 fights after scouting): the planner's predicted damage taken matches reality
(light: predicted 10.3 vs actual 8.1 HP per press; roll 4.0 vs 3.2), but it picks a light attack 78% of the time.
Each light deals about 46 of the boss's 1200 HP (3.8%) for about 10 of my 100 HP (10%): a losing HP race that the
fixed risk weight of 2.5 calls profitable.

## G6: risk weight from the HP-race exchange rate
`LP_NORM=k`: risk = k x (boss HP left / my HP left), clipped to [1, 40], so a trade is taken only when it removes
a larger fraction of the boss's remaining HP than of mine (a first-order win-probability objective; it gets more
careful as I get low and bolder as the boss gets low).
| config | wins / 90 | damage | timeouts |
|---|---|---|---|
| fixed risk 2.5 (G5) | 7 | 64% | 0 |
| LP_NORM=0.5 | **21** (8, 9, 4) | 61% | 0 |
| LP_NORM=1 | 4 | 34% | 60 (stalls) |
LP_NORM=0.5 vs G5: Fisher p = 0.008 (2 configs tested; Holm-adjusted 0.016). Replication on fresh seeds 4-6 running.

### G6 replication on fresh seeds 4-6: replicated
| config | seeds 4-6 | pooled seeds 1-6 |
|---|---|---|
| fixed risk 2.5 | 4/90 (2, 2, 0), 61% damage | 11/180 (6%) |
| LP_NORM=0.5 | **21/90** (7, 3, 11), 65% damage | **42/180 (23%)** |
Fresh seeds alone: Fisher p = 0.0004; pooled p < 1e-5. LP_NORM=0.5 is now the Godot agent's default.
Reading: the planner's world model was fine; its objective was wrong. Valuing damage by the fraction of each
side's remaining HP (what actually decides the fight) almost quadruples wins. The gap to the scripted expert at the
same decision rate (12/30 = 40%) is now about half of what it was.

## G7: risk strength and imagination samples (seeds 1-3, boss v3)
| config | wins / 90 | damage | timeouts |
|---|---|---|---|
| LP_NORM=0.5 (G6) | 21 (8, 9, 4) | 61% | 0 |
| LP_NORM=0.7 | **33** (10, 14, 9) | 69% | 11 |
| LP_NORM=0.5, K=16 futures | 12 (3, 3, 6) | 55% | 4 |
| LP_NORM=1 (G6) | 4 | 34% | 60 |
0.7 is better on these seeds (replication on 4-6 running, plus 0.85). Doubling the imagined futures *hurt*; one
reading is that fewer samples act as exploration noise in the argmax, which helps a model that is still learning.

### G7b: 0.7 on fresh seeds 4-6, and 0.85
| config | seeds 1-3 | seeds 4-6 | pooled |
|---|---|---|---|
| LP_NORM=0.5 | 21/90 | 21/90 | 42/180 (23%) |
| LP_NORM=0.7 | 33/90 | 22/90 | 55/180 (31%), 35 timeouts |
| LP_NORM=0.85 | 9/90, 48 timeouts | | |
0.5-0.7 is a plateau (the seeds 1-3 edge for 0.7 did not replicate); above it the agent stalls. Default stays 0.5.
The stalls point at the remaining gap to the expert: the planner rarely finds the safe punish windows (after
string-ending swings) that the expert uses, so a careful planner waits instead of attacking.

## G8: second-order boss model (null)
Transitions conditioned on the last two boss moves (`LP_ORDER2=1`, backs off to first order with <3 samples), so the
planner could tell where in a string the boss is and when the string ends. Seeds 1-6 vs boss v3:
**39/180** (8, 7, 5, 5, 8, 6) vs 42/180 first-order; Fisher p = 0.80. No gain; left off by default.
The string structure is not what separates the planner from the expert.

## G9: crude oracle threat model (diagnostic, negative)
Planner with a hand-written "true" hit model (hit if inside the measured active window, scaled by move speed, and
within 3.2 m) in place of its learned hit table (`scripts/godot_oracle_threat.py`): **3/90** wins, 39% damage, vs
21/90 with the learned table. The learned table captures what the crude oracle misses (lunge reach, delayed swings,
arc and bearing), so the learned threat model is not the obvious bottleneck either.

## G10: honest perception (reading the boss's moves from its noisy pose)
**The giveaway.** Recording the boss's visible pose with true labels showed its moves were recognisable from 2 frames
(99%) because clips popped: each move's first frame is its own start pose. Real games cross-fade. Added `blend=N`
(boss cross-fade from the held pose over N frames; v1-v3 results above used no blending) and the clip now switches
with the move clock. With 8-frame blending and 5 cm Gaussian pose noise, nearest-neighbour recognition given onset
needs ~6 frames for 96% (offline, labels known).
**Label-free recogniser** (`godot_env/percept.py`): the agent sees the boss's 6 bones and weapon segment with 5 cm
noise every 0.1 s. From onset it compares the motion (frame-to-frame change, which cancels the cross-fade's starting
pose) with remembered attacks; finished attacks are filed into moves by online clustering over the whole movement
(a new move opens when nothing is close, CRP-style). Until 2 steps are seen the move is "attack?". Offline on 688
attacks: 21 clusters, 100% pure (6 true moves, split by variants such as held swings); online label correct 77% at
0.1 s after onset, 94% at 0.2 s, 98% at 0.4 s. The planner's world model relabels an attack in place as its name firms up.
Still a game hint: attack *onset* (leaving locomotion) and the locomotion state names.

| boss v3, blend 8, seeds 1-3 | wins / 90 | damage |
|---|---|---|
| planner told the move | 22 (7, 10, 5) | 63% |
| planner reading the move from noisy pose | 19 (7, 6, 6) | 63% |
Seeds 1-6: **told 36/180 (20%)**, **honest 32/180 (18%)**, damage 57% vs 56%; Fisher p = 0.69. Reading the boss from
noisy pose costs about 2 points of win rate, not significant: the recogniser names a move well before its swing
lands (earliest active windows are 0.5 s or more in, except the stab), so the planner rarely acts on a wrong name.

## G11: learning with experience (boss v3, 3 seeds x 100 fights)
| fights | 1-25 | 26-50 | 51-75 | 76-100 |
|---|---|---|---|---|
| wins / 75 (seeds 7, 8, 9) | 14 | 17 | 27 | 24 |
| mean damage | 66% | 63% | 71% | 72% |
Second half 51/150 (34%) vs first half 31/150 (21%), Fisher p = 0.014. The online world model keeps improving past the
30-fight protocol used above: by fights 51-100 the planner reaches about 34%, close to the scripted expert at the
same 0.1 s decision rate (40%). Seed 9 stays flat, so it is not universal. A 200-fight run (seeds 10-12) is next.

## G12: 200-fight learning curve (boss v3, seeds 10-12)
| fights | 1-25 | 26-50 | 51-75 | 76-100 | 101-125 | 126-150 | 151-175 | 176-200 |
|---|---|---|---|---|---|---|---|---|
| wins / 75 | 12 | 18 | 21 | 17 | 25 | 26 | 21 | 27 |
Win rate climbs from 16% to about 33% (fights 101-200: 99/300) and levels off there, near the scripted expert at the
same 0.1 s decision rate (40%). Together with G11, six seeds show the same shape: most of the gain comes in the first
~100 fights of online learning, then a plateau.

## G13: honest perception over 100 fights (boss v3, blend 8, seeds 7-9)
| fights | 1-25 | 26-50 | 51-75 | 76-100 | total |
|---|---|---|---|---|---|
| told the move | 15 | 12 | 16 | 15 | 58/300 (19%) |
| honest (recogniser, global memory cap) | 10 | 6 | 10 | 10 | 36/300 (12%) |
| honest (per-move memory cap) | 9 | 3 | 15 | 10 | 37/300 (12%) |
Over long runs honest perception costs about 7 points (19% vs 12%, Fisher p = 0.025); over 30 fights the gap had looked
small (G10). Two other findings:
- With blending, even the told planner does **not** improve over 100 fights (flat ~19%), while on the same seeds
  without blending it climbed to 34% (G11). Blending changes the first frames of every swing (the weapon starts
  from the previous pose), so the learned timing tables see more varied hits; why that stops the improvement is open.
- The recogniser keeps opening moves (31-35 by fight 100 for 10 true clips), so the planner's statistics are spread
  over ~3x more "moves" than exist. Next: a looser filing threshold (0.12 gave 16 clusters at 98.5% purity offline).
- Looser filing threshold (`--thr 0.12`): 21-23 moves by fight 100, **46/300 (15%)**, blocks 4, 13, 15, 14: between
  the default recogniser (37/300) and being told (58/300); neither difference is significant (p = 0.34, 0.24).
  Replication on seeds 10-12, with a told + blend baseline, is running.

### G13d: replication on seeds 10-12 (100 fights each, blend 8)
| | seeds 7-9 | seeds 10-12 | pooled (600 fights) |
|---|---|---|---|
| told the move | 58 | 63 (13, 15, 16, 19 per 25) | 121 (20%) |
| honest, `--thr 0.12` | 46 | 47 (9, 16, 13, 9 per 25) | 93 (15.5%) |
Honest perception costs about 4.5 points over long runs (Fisher p = 0.04). With blending the told planner improves
only mildly (seeds 10-12) or not at all (seeds 7-9), unlike without blending (G11-G12).

## G14: transfer from boss v3 to boss 4 "the Duelist"
Boss 4 (`boss=4`): a one-handed fencer at scale 1.9 (diagonal cuts, a dual slash, a thrust, a one-handed chop with a
shockwave, a faster leap; fair rules as in v3). The first version at the v3 scale was trivial (90/90): the one-handed
cuts passed over the knight's head, only shockwaves hit. At scale 1.9 the v3-tuned scripted expert loses every fight
(0/10, 42% damage) while the learned planner learns it.
Fresh planner on boss 4 (seeds 1-3, fights from seed offset 100): **30/90** (13, 9, 8), 59% damage.
A first transfer run (planner pre-trained 50 fights on v3) gave 12/90, but it was invalid: move names were mapped to
ids in arrival order per process, so a pre-trained model read the Duelist's moves as v3's (results/invalid/). Models
now store their name -> id map.
| boss 4, seeds 1-3, 30 fights | wins / 90 | per 10 fights | damage |
|---|---|---|---|
| fresh planner | 30 (13, 9, 8) | 8, 13, 4 | 59% |
| pre-trained 50 fights on boss v3 | 26 (14, 6, 6) | 5, 9, 11 | 54% |
No transfer (Fisher p = 0.63). What carries over is the agent's own body and its damage-by-distance table, which
were learned against a bigger boss (scale 2.3 vs 1.9), and the boss's moves are new, so their hit tables start from
the flat prior either way. A pooled prior (new moves start from what known moves did) is the obvious next test.

## H1: making the player fight like a human (LLM-critic loop, Nov 29)
Aryan: "attacking before the boss is even there and not moving around ... not fighting like a real human".
Tools: `scripts/humanlike.py` (per-0.1 s traces + metrics), `scripts/llm_critic.py` (headless `claude -p` coach scores 5 s
snippets 1-10 and tags issues), `scripts/llm_pairwise.py` (blind A/B judge), `scripts/hl_compare.py`.
Protocol: boss v3, planner pre-trained 50 fights (results/models/v3_s{1,2,3}.pkl), 6 evaluation fights per seed, fight
seeds 1000*s+200.. (the same fights for every round).

| round | change (env flags) | wins/18 | whiff | swings beyond 2.2 m | roll share | taken /min | critic |
|---|---|---|---|---|---|---|---|
| base | - | 5 | 32% | 32% | 59% | 114 | 3.3 |
| r1 | costs: roll 4, swing 6 (LP_C_*); flank bonus (LP_SIDE) | 7 | 24% | 25% | 35% | 141 | 3.5 |
| r2 | no swing while the boss's current move still threatens me (LP_GATE) | 9 | 25% | 32% | 25% | 132 | 3.3 |
| r3 | wait at 3.2 m while it threatens, step in to punish (LP_SPACE); no swings beyond reach (LP_REACH); keep strafing (LP_STICK) | 12 | 6% | 0% | 24% | 108 | 3.3 |
| r4 | no rolls when nothing is coming and the boss is >4 m (LP_RGATE); drink only when safe | 16 | 5% | 0% | 16% | 106 | 3.7 |
| r5 | threat checked +-0.6 m around me; at most 2 hits per opening (LP_MAXCHAIN) | 16 | 19% | 0% | 17% | 92 | 3.7 |
| r6 | count the likely next move of a string when my swing would outlast the current one (LP_NEXT); no rolls when nothing is coming at any distance (LP_RGATE_D=0); no swing cost on a clean opening (LP_OPEN) | 18 | 14% | 0% | 10% | 95 | 3.3 |

Fresh-fight replication (fight seeds 1000*s+400.., 10 per seed, 30 per arm): r5 28/30, r6 28/30 (same wins), with r6
cleaner: whiffs 18% -> 10%, roll share 14% -> 9%, punish rate 57% -> 61%, damage taken 96 -> 86 per min.
Blind judge: r6 preferred over r5 13/23 (57%, n.s.); over the expert 7/24 (29%, CI 15-49%; r5 was 21%).
Note: on these fights the planner now wins far more than the scripted expert (expert 9/18 on the H1 fights, 8/30 on
seeds 600..), so "the expert" is a style reference, not a strength ceiling, from here on.

**Critic v2** (`CRITIC_V2=1`): the rubric now states each move's strike window (what a human sees on screen), so punishes
in recovery are not called greedy. Scores: base 3.4 < r6 3.8 ~ r5 4.1 < expert 4.3 (12 snippets each; +-0.3 noise). It still
flags "attack into swing" on 12/12 agent snippets, and the notes are now specific and correct: the agent starts swings
at the very start of a new move (spin@0.08, stab@0.05, chop wind-up), whose strike lands inside its 0.8 s commitment.
Next fix (r8, LP_GATE_WIDE): check the threat at every bearing and 0.8 m closer (the boss turns to track; my swing lunges).

**Human reference tools:** `godot_arena` mode=human (keyboard play, same trace format, plus a summary row per fight),
packaged for Windows as /mnt/project-files/cog-ai/final-project/human_play/souls_arena_play.zip; `scripts/human_import.py`;
`scripts/hl_wasserstein.py` (per-feature 1-D Wasserstein distances to a reference player, scaled by its spread, with a
bootstrap interval). Against the expert as a stand-in reference: base 1.64 > r1 1.37 > r3 1.29 > r2 1.15 > r4 1.09 >
r5 1.06; random 2.45. **piKL** (`arena3d/policy_prior.py`, LP_PIKL, LP_PIKL_REF): a cloned table pi_ref(action kind |
distance band, bearing band, boss phase) added as lam*log pi_ref to the planner's values; to be fitted on Aryan's traces.

**Is the critic any good?** Absolute scores: random 3.0 < agent r5 3.7 (re-run 3.7) < scripted expert 4.3: right order,
squeezed scale. Blind pairwise judgements are sharper: r5 preferred over base 18/24 (75%, CI 55-88%); random preferred
over base 9/24 (38%: the old agent was barely distinguishable from random); r5 preferred over the expert only 5/24
(21%, CI 9-41%). So the play is clearly more human than before but still well short of the scripted expert, which
stands still and waits a third of the time, rolls on 12% of decisions and almost never whiffs.
Caveats: the expert is not a human; a human reference (Aryan playing 6 fights in the same trace format) is the next
step, and the flags are hand-written priors distilled from the critique, not learned.

## G15: pooled prior across moves (null / harmful)
`LP_POOL=2`: each move's hit table starts from the pooled table of all attacks seen (2 pseudo-counts) instead of a flat
5%. Boss 4, seeds 1-3, same fights as G14: fresh 30/90 -> **fresh + pool 15/90**; v3-pretrained 26/90 -> **+ pool 20/90**.
Pooling makes every move look as dangerous as the average attack at that time and place, so the planner over-avoids
until each move's own data overrides it. Off by default. A shape-aware prior (predict a move's danger from its weapon
sweep, as the reviewer suggested) would be the better version.

## H2: boss v3's spin, whirl and stab never hit (benchmark bug) -> boss 5 (spec written before any boss-5 run)
While chasing the critic's "attacks into the spin" complaint: in every boss-v3 trace (agent and expert alike), damage only
ever came from slice, chop and leap. The learned hit tables agree: spin 0/3627 vulnerable frames hit, whirl 0/3031,
stab 2/1812. Cause: the boss keeps a minimum body separation, so during a swing the player always sits at the same
distance, and the axe passes 0.47 m (spin), 0.56 m (whirl), 0.45 m (stab) from the player's body segment against a
0.45 m hit radius (slice passes at 0.42, chop at 0.36). Three of six moves were harmless decoys, and the planner had
correctly learned to attack through them, which is exactly the behaviour the critic (and Aryan) called non-human.
**Boss 5 spec** (`boss=5`): boss v3 unchanged except hit radius 0.6 m (body radius ~0.35 m plus blade). Frozen now.
Protocol: same as H1 fresh fights (seeds 1000*s+400.., 10 per seed, s=1..3); report expert, r6 flags with v3-pretrained
models (they must unlearn "spin is safe"), and r6 flags from scratch.

## H3: a human reference from real Elden Ring footage (Nov 30)
Aryan won't record himself, so the reference is the 5 public no-commentary fights already used for timing in B22
(3 Margit, 2 Godrick; 19.5 min of video, 12.8 min of labelled fighting). `scripts/footage_player.py`: 4x3 contact
sheets at 5 fps (499 sheets), each annotated by a headless vision model (`claude -p` with Read) for the player's state,
coarse distance, the boss's phase, and the frames where rolls, attacks, heals, hits and boss strikes start. Spot check
by eye on 3 sheets: most events right to +-0.2-0.4 s; flask drinks are sometimes called attacks and the player's
weapon arts sometimes called boss strikes. Treat the numbers as +-30%.

**Human statistics vs ours** (`scripts/human_gap.py`; rates per boss strike since bosses differ in tempo; gap = mean
|log ratio| to the human over 7 features, 0 = human):

| player | rolls / strike | attacks / strike | roll lead (s) | punish delay (s) | attacks / opening | openings left alone | idle share | gap |
|---|---|---|---|---|---|---|---|---|
| **human (footage)** | 0.49 | 0.63 | 0.3 | 1.0 | 0.61 | 58% | 37% | 0 |
| base | 5.86 | 3.24 | 0.6 | 0.9 | 3.07 | 20% | 2% | 1.50 |
| r1 | 3.37 | 2.86 | 0.6 | 0.9 | 2.70 | 26% | 6% | 1.20 |
| r3 | 2.66 | 1.83 | 0.6 | 1.0 | 1.75 | 41% | 9% | 0.90 |
| r5 | 1.47 | 1.07 | 0.6 | 0.7 | 0.99 | 40% | 20% | 0.59 |
| r6 | 0.96 | 1.19 | 0.6 | 0.8 | 1.12 | 32% | 21% | 0.57 |
| r6 (fresh fights) | 0.92 | 1.18 | 0.5 | 0.8 | 1.11 | 34% | 21% | 0.53 |
| scripted expert | 1.11 | 0.26 | 0.1 | 1.5 | 0.26 | 75% | 34% | 0.63 |
| random | 1.04 | 2.14 | 0.7 | 1.1 | 1.91 | 19% | 6% | 0.99 |

The LLM-critic rounds, written without seeing any human data, moved the agent steadily toward real players
(gap 1.50 -> 0.53), and it is now closer to them than the scripted expert is. That is independent validation of the
critic loop. What is left: the agent still swings about twice as often per opening (1.1 vs 0.6), leaves fewer openings
alone (34% vs 58%), rolls on about twice as many strikes (0.9 vs 0.5) and stands still less (21% vs 37%).
Next (r9): piKL toward a style prior cloned from the footage (`FootagePrior` in arena3d/policy_prior.py, contexts =
distance band x boss phase, data/footage_prior.pkl).

### H3b: closing the human gap (fresh fights, 30 per arm, boss v3)
| round | change | wins/30 | whiff | taken /min | attacks / opening | idle share | human gap |
|---|---|---|---|---|---|---|---|
| r6 | (reference) | 28 | 10% | 86 | 1.11 | 21% | 0.53 |
| r9 | + piKL toward the footage prior, lam 2 | 26 | 11% | 94 | 1.13 | 26% | 0.53 |
| r10 | + footage prior, lam 6 | **29** | 7% | 77 | 1.06 | 31% | 0.48 |
| r11 | r6 + one hit per opening (LP_MAXCHAIN=1) | 28 | 7% | **73** | 0.86 | 24% | 0.48 |
| r12 | footage prior lam 6 + one hit per opening | 26 | **4%** | 88 | 0.85 | 31% | **0.40** |
| r13 | footage prior lam 12 | 22 | 4% | 99 | 1.03 | 41% | 0.43 |

A learned prior from real players (r10) makes the agent both more human and slightly stronger (fewest hits taken of
any piKL arm); pushing it harder (lam 12) over-idles and costs wins, the usual piKL trade-off. r10 is the best
balance, r12 the most human-like. Win differences vs r6 are within noise (Fisher p >= 0.67) except r13 (22 vs 28, p = 0.08).
Blind LLM judge (24 pairs each): r12 preferred over r6 17/24 (71%, CI 51-85%); vs the scripted expert r12 6/23 (26%)
against r6 3/24 (12.5%). Judge and footage disagree about the expert: the judge still prefers its cautious style, while
real players sit closer to the agent (expert gap 0.63 vs r12 0.40). Footage-based numbers are the better target;
the judge is kept as a second opinion.
**Default from Nov 30:** `godot_env/agent.py` (and everything importing it, e.g. scripts/humanlike.py) now runs the r10
setup by default; `LP_STYLE=0` restores the pre-H1 planner. Clip: videos/humanlike_footage_prior.mp4 (fight 2406, same
model v3_s2: pre-H1 dies at 27% boss damage, r10 wins with 60 HP). Of the 3 fights rendered (2201, 2402, 2406) the old
planner lost all 3 and r10 won 2 (2402, 2406); 2201 is lost by both.

## H4: boss 5 (hit radius fixed) is hard for everyone so far
- Measured first-contact times on boss 5 (stand-still player at 1.8 m, 10 fights): slice 0.40 s of animation, chop
  0.77/0.96, spin 1.17, whirl 0.60 per loop, stab 0.05 (after its frozen wind-up), leap 0.95. The scripted expert's
  windows (start of the fast swing) are far earlier for spin (0.6) and whirl (0.0), so it rolled too early.
- Expert on boss 5, H1 protocol fresh fights (30): old windows 1/30 wins, 37% damage; contact-time windows
  (`script_bot.configure(5)`) 0/30, 42%. Still dies, mostly to slice, stab and whirl. (Note: before this change
  run_policy never applied the per-boss leap window, so the H1 "expert" on v3 used v1 leap timing; that is one reason
  it won 9/18 there and not the ~70% of G-series runs.)
- Learner from scratch on boss 5 (r6 flags, 3 seeds x 50 fights): boss damage per 10 fights 0-10% -> ~37%, 0 wins;
  still rising. Continuing 100 more fights per seed with the r10 defaults (results/godot_b5b_train_s*.jsonl).
- Roll cost test on v3 (r14 = r12 + roll cost 14): rolls per strike 0.87 -> 0.54 (human 0.49), but attacks rose,
  gap unchanged at 0.40, damage taken up (103/min), 26/30 wins. Not adopted.
- **Dodge oracle** (`scripts/dodge_oracle.py`: replay a fight deterministically to an attack's onset, roll back or
  sideways at onset+k frames): slice is dodgeable by a roll in the first ~14 frames, leap by a late roll (~18-26
  frames), but the **whirl is only avoided by rolling on its very first frame**: at melee range its first loop lands on
  frame 1 (measured active window starts at 0.0), which no reactive player can beat, and the later loops catch the roll
  recovery. Boss 5 is therefore unfair. **Boss 6 spec** (written before running it): boss 5 + whirl wind-up of 0.3 s of
  animation per loop (`a0min`, as for the Duelist's diagonal). Nothing else changes.
- Boss 6 checks: with "roll, then keep backing off", every move has a dodge window (whirl: first roll within ~20
  frames of onset; stab: within ~12 frames, about 0.4 s, which is tight but within reaction time; slice, spin, leap: wide).
  The scripted expert still loses all 30 fights on boss 6 (39% damage, killed by slice and stab, often while locked in
  its own punish or roll recovery), so it no longer serves as a ceiling. The benchmark question now is whether the
  learner can find the windows (3 seeds x 60 fights from scratch running).
- Learner from scratch on boss 6 (r10 defaults, 3 seeds x 60 fights): boss damage per 10 fights 5-9% -> 17-28%,
  0 wins, plateau like boss 5. Its hit tables do learn the newly dangerous moves (spin, stab, whirl now 11-34 hits
  each), so the limit is elsewhere.

## H5: an animation clock for delayed swings (LP_ACLOCK)
Hypothesis: the planner keys hit tables and imagined boss paths on observations since onset. Stab (and roll-read
swings) freeze their wind-up for a variable hold, so the same tau means different swing phases across instances and
the learned danger is smeared over ~0.5 s. A player sees the pose, i.e. the animation phase, which stands still during
the hold. LP_ACLOCK=1: key the hit table on the animation clock, store it with each remembered instance, and when
imagining the current move sample only instances whose clock so far matches what was seen (inference over the hold).
Test: boss 6 from scratch, same seeds and fights as above (results/godot_b6ac_train_s*.jsonl).
Result (boss 6, last 30 training fights per arm, 3 seeds): tau clock 25.0% boss damage (SE 1.5), animation clock
28.1% (SE 1.4): +3 points, about 1.5 SE, not significant; 0 wins either way. Kept as an option (LP_ACLOCK=1), not
default. Next: where exactly the learner dies on boss 6 (eval traces results/hl/b6ac_eval_*).
Where the learner dies on boss 6 (b6ac models, 30 eval fights, 0 wins, 31% damage): chop does most damage (2052 of
4382 HP), and the most common situation before a hit is *mid-roll*, especially forward-diagonal rolls into the chop.
Boss v3+ reads early rolls (pressed 0.25-0.5 s before the swing) and holds the swing so it lands as the i-frames end.
The planner imagines the boss's swing on its normal schedule, so it rolls early and gets caught: a theory-of-mind gap.

## H6: modelling that the boss reacts to my roll (LP_READ, needs LP_ACLOCK)
The world model now logs, per move and clock bin at my roll press, how often the boss's swing clock then freezes and for
how long (`WorldModel._log_read`, `p_read`). In imagination, a roll pressed now freezes the boss's pose and swing clock
for the learned hold with the learned probability, so a too-early roll correctly looks like it gets caught. Test: boss 6
from scratch, same seeds and fights (results/godot_b6rd_train_s*.jsonl), vs animation clock alone (28.1%).
**Result: negative.** Last 30 fights per arm, boss 6: tau clock 25.0%, animation clock 28.1%, + roll-read model
**19.3%** (SE 1.1), 0 wins in all. Learning roll reads from raw clock freezes made rolls look caught too often (the
table cannot tell a read from the stab's own built-in delay or a late, unread roll in the same clock bin), so the agent
stopped rolling and took hits standing. A cleaner version would condition on the time to the strike at my press
(reads only happen 0.25-0.5 s before it) and subtract the move's hold rate without a roll. LP_READ stays off.
**H6 v2 (LP_READ=2):** key the read table on the lead to the learned strike time at my press (strike = first clock
step where the hit table passes 15%), and count only holds beyond the move's own freeze rate at that clock without a
roll. Boss 6, seeds 1-3, last 30 fights: **33.9%** (SE 2.1) boss damage and the first boss-6 win, vs 28.1% animation
clock alone and 25.0% baseline. Replicating on seeds 4-6 (both arms) before believing it.
**Replication (seeds 4-6):** animation clock 26.1%, + read v2 27.6%; the seed 1-3 gap (+5.8) shrank to +1.5. Pooled
over 6 seeds x 30 fights: 27.1% vs 30.7%, Mann-Whitney p = 0.16; 1 win each arm. A weak, unconfirmed positive. The
lesson from G4 holds again: the first-seed effect was about 2x the real one. LP_READ=2 stays opt-in. The boss-6 ceiling
(~30% damage, ~0 wins after 60 fights) is the open problem; candidates: longer training, roll-timing priors from the
footage (humans roll a median 0.3 s before impact; our agent 0.5-0.7 s, exactly the window the boss reads).

## H7: human roll timing from the footage breaks the boss-6 plateau
Footage (H3): humans press roll a median 0.3 s before impact; our agent 0.5-0.7 s, which is exactly the window in
which boss v3+ reads a roll and holds its swing to catch it. `LP_LATEROLL=0.4` (with LP_ACLOCK): no roll while the
learned strike of the current move is more than 0.4 s away (strike = first clock step where the hit table passes 15%).
Boss 6 from scratch, 6 seeds x 60 fights, last 30 fights per seed:

| arm | boss damage | per seed | wins (all 360 fights) |
|---|---|---|---|
| animation clock (b6ac) | 27.1% (SE 1.1) | .29 .30 .26 .19 .30 .29 | 1 |
| + roll-read model v2 (b6rd2) | 30.7% (SE 1.5) | | 1 |
| **+ human roll timing (b6lr)** | **40.5%** (SE 1.9) | .55 .50 .32 .45 .31 .30 | 3 |

Mann-Whitney vs b6ac p = 3e-6; better or equal on every seed. A single human statistic, taken from real players'
footage, did more than the learned theory-of-mind model of the same mechanic: humans already know not to roll early
against a boss that reads rolls. (The learned read model could in principle discover this; with 60 fights it does not.)
On boss v3 with the old v3-pretrained models (r15 = r10 defaults + LP_LATEROLL=0.4, 30 fresh fights): wins 29 -> 23
(Fisher p = 0.05), damage taken 77 -> 107/min, human gap 0.48 -> 0.37 (rolls per strike 0.41 vs human 0.49). Caveat:
those models' hit tables are keyed on the old observation clock, so their strike estimate is off for the animation
clock the rule uses. So the rule is not made a global default: it is used with animation-clock models (boss 6 runs),
and v3 needs a re-trained animation-clock model before judging it there.
**Fair test on v3** (fresh animation-clock models, 3 seeds x 50 training fights each, then 30 fresh eval fights):
animation clock alone (r17) **30/30 wins**, 87 HP taken/min, human gap 0.42; + human roll timing (r16) 25/30
(p = 0.05), 108/min, gap 0.44 (its roll lead does move to 0.4 s, closer to the human 0.3). So the roll-timing rule
helps a lot on boss 6 and not on v3. The animation clock is now the Godot agent's default (LP_ACLOCK=1; old models
need LP_ACLOCK=0); LP_LATEROLL=0.4 is recommended for boss 6. Learning the roll threshold per boss, rather than
fixing it from footage, is the obvious next step.

## H8: the agent learns the roll timing itself (LP_LEARNROLL)
The world model counts, per move and lead-to-strike bin at the roll press, how often the roll got caught (hit before the
move ended); the planner skips rolls in bins caught > 40% of the time (>= 4 samples). No footage number involved.
Boss 6 from scratch, 6 seeds x 60 fights, last 30 per seed: **38.7%** (SE 1.6; per seed .46 .27 .47 .52 .22 .37), 2
wins; vs animation clock 27.1% (p = 2e-7) and vs the fixed footage rule 40.5% (p = 0.89, indistinguishable). The agent
rediscovers what human players know (don't roll early against a boss that reads rolls) from its own failures.
Longer training with the fixed rule (seeds 1-3, fights 61-160): damage per 20 fights seed 1 .53 -> .55, seed 2 .42 -> .57,
seed 3 .22 -> .30; 9 wins in 300 fights. Boss 6 is learnable, slowly, and seed-dependent.

## H9 spec (written before any run): held-out boss 7
Boss 7 = boss 6 with the opposite timing pressure: it **never reads rolls** (no held swings), but **slice and chop swing
twice** back to back (2 loops), so a roll timed tight to the first contact leaves the player in roll recovery for the
second. Purpose: the boss-6 footage cutoff ("never roll more than 0.4 s early") was chosen knowing boss 6; a learned
roll-timing rule must adapt here rather than carry over. Protocol: 6 seeds x 60 fights from scratch each arm: animation
clock only; + fixed cutoff 0.4 s; + learned roll timing (LP_LEARNROLL, threshold 0.4 and 4 samples, locked now);
report last-30 damage dealt, damage taken, wins, and seed-level tests (n = 6).
Also running (reviewer): random roll-drop control on boss 6 matched to the cutoff arm's rolls per strike.

### H8b: learned roll timing on v3 (no-regression check) — regression
LP_LEARNROLL=1 (drop a roll when the current lead bin's caught rate > 0.4, >=4 samples), v3 models retrained with it
(v3learn, 3 seeds), 30 fresh fights (r18f): **21/30 wins, 88% dmg, 113.6 HP/min taken**, vs r17 (animation clock only)
30/30 and 87/min. On v3, spin/whirl/stab never hit, so "caught" counts are dominated by slice/chop where *every*
lead is caught sometimes; an absolute threshold then drops rolls the agent needs. Rule 1 fails the no-regression bar.

### H8c spec (written before any run): relative rule LP_LEARNROLL=2
Defer a roll at lead bin b only if some *later* bin b' < b (each with >=4 samples) has caught rate at least 0.2 lower
than b's: caught(b) > min caught(b') + 0.2. Absolute danger alone no longer drops rolls; only evidence that waiting
helps does. Same protocols: boss 6 (6 x 60), boss 7 (6 x 60), v3 retrain + 30 fresh fights. Success = v3 >= 28/30,
boss 6 last-30 damage within 5 points of the 0.4 s cutoff arm, and boss 7 not worse than animation clock only.

### H3c: footage cross-check (reviewer item) — scripts/footage_cv.py, results/hl/footage_cv.json
Split the human reference by boss (Margit 3 clips / 24 blocks of ~24 s, Godrick 2 clips / 28 blocks) and block-bootstrap
(1000 resamples within boss). **Human-vs-human gap, Margit vs Godrick = 0.26 (95% CI 0.15-0.52).** That is the noise
floor of the metric: two sets of real winning players differ by that much. Biggest between-boss differences: idle share
(0.48 vs 0.26) and roll lead (0.4 s vs 0.2 s; 5 fps quantisation makes this feature coarse, CI 0.2-0.6 s pooled).
Sim gaps against the block-pooled reference (slightly different from H3 because events are merged per block):
base 1.60 [1.43, 1.67], r6 0.63 [0.47, 0.69], r10 0.58 [0.40, 0.64], r12 0.49 [0.32, 0.56], r15 0.47 [0.28, 0.52],
r17 0.52 [0.36, 0.58], scripted expert 0.53 [0.48, 0.71]. Every agent is closer to Margit players than to Godrick
players (r15: 0.36 vs 0.51). Reading: the base->r6 drop is far outside the noise; r6->r15 is a consistent trend but
consecutive rounds overlap, and r15 sits ~1.8x the human-human floor. Limits: footage shows only wins (survivorship),
5 clips, labels from a vision LLM (hand-labelling ~20 sheets still to do).

### H3d: label spot-check, 20 random sheets (results/hl/footage_hand_labels.txt)
20 contact sheets drawn at random (seed 7) and labelled by a second, independent pass (Claude reading the sheets blind
to the stored labels; not a human annotator). 12 of 20 sheets are cutscenes, menus or walking with no boss, and both
passes agree on all events there. On the 8 fight sheets: boss strikes 9 (spot-check) vs 7 (stored), rolls 3 vs 4,
attacks 6 vs 4. Exact agreement on 3 of 8 fight sheets; disagreements are one event either way, mostly in blurry
close-range frames. Two systematic problems found:
1. **Cutscene / after-fight frames labelled as fighting.** margit_01 sheet 24 (intro cutscene) is stored as 12 "idle,
   close" frames and sheet 59 (walking away after the win) as 12 "run" frames. That inflates the Margit idle share
   (part of the 0.48 vs 0.26 gap in H3c; see H3e: after filtering it is 0.41 vs 0.24, so most of the gap is real).
2. **Stored labels undercount strikes and attacks** by about 20-30% on fight sheets, so per-strike rates carry about
   that much label noise in both directions.
Consequence: the idle-share feature is the least trustworthy of the seven; next step is to drop frames where the boss
health bar is not on screen (detectable from pixels) before computing it.

### H3e: boss-health-bar filter (scripts/footage_bossbar.py)
Fight frames always show the boss health bar (a thin dark-red line at 80% of frame height). A pixel test (best row's
dark-red fraction > 0.04; non-fight frames score exactly 0) keeps 8.0 of the 12.8 "fighting" minutes: 38% of frames
the vision LLM called fighting were cutscenes, menus, or walking. Checked by eye on the 20 spot-check sheets (agrees on
all; the dying-boss sheet is dropped, correctly). Filtered human reference (results/hl/footage_stats_bar.json):
rolls/strike 0.49 (same), roll lead 0.4 s (was 0.3), punish delay 1.0 s (same), attacks/opening 0.59 (0.61), idle
openings 0.60 (0.58), idle share 0.33 (0.37). Idle share Margit 0.41 vs Godrick 0.24 even after filtering, so that
difference is mostly real (Margit players wait more).
Re-run of H3c with the filter: **human-vs-human gap 0.23 [0.16, 0.52]**; base 1.49 [1.38, 1.64], r6 0.51, r10 0.47,
r12 0.38 [0.28, 0.54], **r15 0.36 [0.25, 0.52]**, r17 0.41, scripted expert 0.62. The best agent's interval now
overlaps the human-vs-human interval: on these 7 features and this footage, r15 is not reliably distinguishable from
"a different set of human players". The filter is now on by default (FOOT_BAR=1); earlier rounds' numbers in H1-H3
used the unfiltered reference and stay as reported.

### H10 spec (written before any run): learn the roll cutoff per boss (Thompson sampling, reviewer item)
LP_TSCUT=1: before each non-scout fight, pick the roll cutoff from {0.3, 0.4, 0.5, 0.6 s, none} by Thompson sampling
on a Gaussian posterior of the fight reward r = damage dealt + 0.3 x HP left/100 (sigma 0.25). Prior: pseudo-count 2 at
mean 0 for every arm, except 0.3 s (the footage value) at mean 0.15. The posterior lives in the model, so it is per boss.
Protocol: boss 6 and boss 7, 6 seeds x 60 fights from scratch; v3, 3 seeds x 50 training then 30 fresh fights (r20f).
Success (all three): boss 6 last-30 damage within 5 points of the fixed 0.4 s arm (40.5%); v3 >= 28/30 wins;
boss 7 not worse than animation clock only, and the chosen-arm distribution differs from boss 6's. Also reported:
deaths before first win, damage taken per minute.

### H7b: matched random roll-drop control (reviewer) — not needed: the cutoff does not reduce rolls
Fresh-fight evals of the trained boss-6 models (seeds 1-3, 10 fights each, fights 400+; results/hl/b6{ac,lr}_ev_*):
animation clock only: 29.6% dmg, 0/30 wins, 1.01 rolls per boss strike, 50.6 HP/min taken;
+ 0.4 s cutoff: **52.2% dmg, 3/30 wins, 1.07 rolls per strike**, 71.8 HP/min taken (fights last longer and trade more).
The cutoff arm rolls slightly *more* per strike, not less, so a random drop "matched to its roll rate" is a drop
probability of 0, i.e. the animation-clock arm itself. "It just rolls less" is ruled out directly: the gain comes from
when rolls happen (early rolls are replaced by later ones), not from how many. Caveat: the roll-lead median from
sim_stats is 0.5 s in both arms (q25 0.2, q75 0.9), so this coarse feature does not show the shift; per-move lead
histograms are the next check.

### H9 results: held-out boss 7 (6 seeds x 60 fights, last 30, seed-level)
| arm | damage (mean ± se) | wins | seeds with any win (fight of first win) |
|---|---|---|---|
| animation clock only | 31.8% ± 3.3 | 1 | 1 (fight 49) |
| + fixed 0.4 s cutoff | 34.2% ± 4.0 | 0 | 1 (fight 16, outside last 30) |
| + learned roll timing (rule 1) | 36.8% ± 6.2 | 2 | 2 (fights 53, 33) |
No pair differs (Mann-Whitney p >= 0.59, paired t p >= 0.39, n = 6). Reading: (1) the boss-6 cutoff does **not hurt**
on boss 7, which was built to punish rolling late, so the 0.4 s rule is not over-fitted to boss 6 in a harmful way;
(2) equally, boss 7 did not separate fixed from learned timing, so it is a weaker held-out test than intended. The
double swing seems to be dodged by the second roll whatever the first roll's timing. Damage taken is not in the
training logs (end HP only); eval runs with traces are needed for it. Rule 2 and Thompson-cutoff arms still running.

## H11 spec (written before any run): theory of mind across bosses (arena3d/boss_tom.py, LP_TOM)
The agent holds hypotheses "this boss thinks like boss j" (each a previously trained world model: move-choice policy
given my behaviour + hit timing) plus an "unknown boss" hypothesis, and does Bayesian inference over them online from
the boss's move choices and from hits on my vulnerable frames (tempered x0.05). The posterior predictive is mixed into
its own counts as pseudo-data (3 pseudo-frames per hit-table cell, 5 pseudo-counts per next-move context), so own
experience takes over as it accumulates. Smoke test: boss 7 is identified as "like boss 6" (p = 0.95) after one
scout fight.
Protocol: from scratch, same seeds and fight seeds as the baselines, 6 seeds x 30 fights (+3 scout):
boss 7 with library {v3ac_s1, b6ac_s1} vs H9's animation-clock arm (first 30 fights);
boss 6 with library {v3ac_s1, b7ac_s1} vs H4's b6ac arm (first 30 fights).
Report: damage in fights 1-15 and 16-30, wins, fight of first win, posterior trajectory. Success: fights 1-15 damage
higher at seed level (one-sided Mann-Whitney p < 0.05) on both bosses, and no loss in fights 16-30.

## H11 result: theory of mind gives a large head start, then over-confidence costs (6 seeds x 30 fights per boss)
| | boss 6 f1-15 | boss 6 f16-30 | boss 7 f1-15 | boss 7 f16-30 |
|---|---|---|---|---|
| ToM (library of 2 other bosses) | **0.306** | 0.322 | **0.212** | 0.232 |
| from scratch (animation clock) | 0.116 | 0.247 | 0.106 | 0.306 |
| one-sided Mann-Whitney p (ToM > scratch) | **0.001** | 0.12 | **0.002** | 0.97 |

Primary criterion met on both bosses: borrowing a similar boss's mind more than doubles damage in the first 15 fights
(every ToM seed beats every scratch seed on boss 6). The "no loss later" criterion fails on boss 7: by fights 16-30 the
scratch agent overtakes (0.31 vs 0.23). The posterior is the reason: it collapses to probability 1.0 on one hypothesis
within one or two fights and never moves again, and it sometimes locks onto the wrong one. Boss 7 seeds 3 and 4 locked
onto v3 instead of boss 6 (its parent) and are the two worst seeds in fights 16-30 (0.19, 0.18); the seeds that locked
onto boss 6 reach 0.22-0.30. On boss 6 the posterior split between v3 (1 seed) and boss 7 (5 seeds). Two causes:
consecutive move choices are scored as independent evidence (hundreds of them, so the likelihood ratio explodes), and
the borrowed pseudo-counts never fade, so a wrong prior keeps steering the planner. This is the textbook failure of
Bayesian policy reuse with a misspecified library: confident, fast, and stuck.

## H11b spec (written before any run): tempered, fading theory of mind
Same protocol and library as H11, two changes: move-choice evidence tempered x0.2 (LP_TOM_TT; hits stay x0.05) so the
posterior can still move after a few fights, and the borrowed prior halves every 8 fights (LP_TOM_HALF) so own data
takes over. Success: keeps the fights 1-15 gain over scratch (p < 0.05 on both bosses) AND fights 16-30 not worse than
scratch (two-sided p > 0.1 and mean within 0.03) on both bosses.

## H12 spec (written before any run): LLM strategist in the training loop (godot_env/llm_strategist.py, LP_LLMSTRAT)
Every 5 fights, Claude (headless) gets a factual debrief computed by the agent (which boss move hit me and what I was
doing, roll timing buckets vs each move's learned strike time with failure counts, my attacks landed / traded, the
history of its earlier dial choices with mean damage and wins, the ToM posterior if present), states hypotheses about
the boss's mind, and sets five planner dials from a fixed menu (roll cutoff, risk weight, attacks per opening, waiting
distance, roll cost) for the next 5 fights. Defaults before the first consult are the r10 style settings.
Protocol: boss 6 from scratch, 6 seeds x 60 fights (+3 scout), same fight seeds as H4/H7. Compare last-30 damage and
wins at seed level with b6ac (fixed defaults, 27.1%), b6lr (fixed 0.4 s cutoff, 40.5%) and H10's Thompson cutoff.
Success: beats b6ac (one-sided Mann-Whitney p < 0.05); stretch: not worse than b6lr. All prompts and replies are
logged in results/llmstrat/ for a qualitative read of the hypotheses.

## H13 spec (written before any run): human reaction delay (LP_REACT) + honest perception
LP_REACT=k: the agent's mind runs k steps (0.1 s each) behind the world: the world model, the boss clock and the
planner's view of the boss all use the observation from k steps ago; only the agent's own body state (free to act,
stamina, HP, position) is current. k = 2 (200 ms, a typical human visual reaction). Honest perception (--honest 0.03:
the move is recognised from noisy poses, not told) on top. Protocol: boss 6, 6 seeds x 60, all with the 0.4 s cutoff:
lr (H7), lr + REACT 2, lr + REACT 2 + honest. Report last-30 damage, wins, and the human gap of fresh-fight evals.
Hypothesis: damage drops (realism costs), and the human gap shrinks (roll lead and punish delay move toward humans).

## H14: neural world model vs count tables (scripts/wm_neural.py, results/wm_neural.json)
**Superseded (leak found):** the network inputs included "took damage on this step", which happens after step t and
is adjacent to the hit target; the count tables had no such input. Numbers below are void; see H14b for the rerun
with only past damage as input.
Data: all boss-3 (v3) per-step traces (0.1 s steps), train seeds 1-2 (388 fights, 273k steps), test seed 3 (194
fights, 133k steps). Targets: the boss's move at the next step, and "I take damage within the next 0.3 s".
| model | next-move log-loss | hit log-loss | hit AUC |
|---|---|---|---|
| count tables (planner's discretisation: move, 0.2 s clock bin, 0.5 m distance bin, my state; with back-off) | 0.173 | 0.047 | 0.978 |
| MLP, same current features, no memory | 0.205 | 0.059 | 0.956 |
| **GRU latent world model (recurrent state over the fight, Dreamer/RSSM-style deterministic path)** | **0.154** | **0.040** | **0.984** |
The recurrent model beats the tables by 11% (next move) and 15% (hits) in log-loss on held-out fights; the memoryless
network is worse than the tables, so the gain comes from **history** (where the boss is in its string, how it has been
reacting), i.e. exactly the latent "boss state" a theory-of-mind model should carry, not from function approximation.
Caveat: most next-step targets are "same move continues"; transition-only scoring and plugging the GRU into the
planner's imagination (as the hit model and next-move sampler) are the next steps.

### H14b: rerun without the leak (inputs: only what is known at step t, incl. damage taken on the previous step)
| model | next-move log-loss | hit log-loss | hit AUC |
|---|---|---|---|
| count tables | 0.173 | 0.047 | 0.978 |
| MLP, no memory | 0.170 | 0.063 | 0.944 |
| **GRU latent world model** | **0.136** | **0.044** | **0.980** |
The recurrent model predicts the boss's next move 21% better (log-loss) than the planner's tables on held-out fights;
for "will I be hit in the next 0.3 s" it is only slightly better (6%, AUC 0.980 vs 0.978): the hit tables are already
near the ceiling given move, clock and distance. So history matters mostly for **what the boss does next** (its
string and its reactions), which is the boss-mind part, not for where swings land. Plan: use the GRU as the planner's
next-move sampler (imagination), keep the tables for hits.

## H15: recurrent boss-mind for the next move (scripts/wm_next.py) + in the planner (godot_env/gru_mind.py, LP_GRU)
Scored only at the last step of each boss move (when the planner samples the boss's next move), held-out seed 3:
| boss (traces) | test transitions | count tables (prev move, distance band, my action) | GRU world model |
|---|---|---|---|
| v3 (23 trace sets) | 7642 | 1.140 | **0.898** (-21%) |
| boss 6 (4 trace sets) | 2009 | 1.106 | **0.947** (-14%) |
### H15b spec (written before any run)
The GRU filters the live fight (same features as the traces) and its next-move prediction is added as 5 pseudo-counts
to the planner's transition counts for the first transition of each imagined future. Boss 6, 6 seeds x 60, all with
the 0.4 s cutoff: (a) GRU trained on boss-6 traces (in-distribution: borrowed experience of this boss, an upper bound);
(b) GRU trained on v3 traces (transfer from another boss). Baseline: b6lr (40.5%). Report last-30 and first-30 damage
and wins, seed level. Success: (b) beats b6lr in first-30 damage (one-sided p < 0.05) without a last-30 loss.

## H16: pro players (RL1 no-hit runs) vs regular players vs agents (scripts/footage_pro.py, results/hl/footage_pro.json)
Six expert videos (Margit x3, Godrick x3; RL1 = rune level 1, no hit taken; 4 distinct players; sources in
results/hl/footage_sources.csv), annotated exactly like the regular footage (5 fps sheets, vision LLM, boss-bar filter).
The bar detector gained a second test (a thin line redder than the rows above and below) because one pro video's colour
grading desaturates the bar (it had 0.2% bar frames before, 68% after; no false positives on the 12 non-fight
spot-check sheets).
| feature | regular players | **pros** (95% CI) |
|---|---|---|
| rolls per boss strike | 0.49 | 0.47 (0.40-0.53) |
| attacks per strike | 0.61 | 0.53 (0.43-0.63) |
| roll lead before impact | 0.4 s | **0.2 s** (0.2-0.4) |
| punish delay after a strike | 1.0 s | **0.8 s** (0.8-1.0) |
| attacks per opening | 0.50 | 0.47 |
| openings left unused | 64% | 65% |
| idle share of fight time | 33% | **21%** (18-24%) |
Pros vs regular players: gap 0.24 (0.12-0.40), about the same size as Margit-vs-Godrick players (0.23). What sets
pros apart: they **roll later** (closer to impact), **punish sooner**, and **stand around less** (they keep moving),
while rolling and attacking about as often.
Agents, gap to pros vs gap to regular players: r15 0.51 vs 0.36; r17 0.56 vs 0.41; boss-6 cutoff agent (b6lr) 0.47 vs
0.31; scripted expert 0.59 vs 0.62. Every learned agent looks more like a regular player than a pro. The largest pro
gap is roll timing: agents roll 0.5-0.7 s before impact; pros 0.2 s. Next: a "pro target" arm (roll cutoff 0.2 s and
an idle penalty) on boss 6, scored against the pro reference.
### H16b spec (written before any run): pro-timed rolls
Boss 6, 6 seeds x 60: roll cutoff 0.2 s (the pro median) vs 0.4 s (b6lr, 40.5%). Report last-30 damage and wins
(seed level) and, from 10 fresh-fight evals per seed, the gap to the pro reference. Hypothesis: closer to pros
(roll lead), damage not lower than b6lr.

## H15b interim (4 of 6 seeds, not a result yet)
GRU next-move prior in imagination (trained on boss 6 traces): last-30 damage 0.451 (3 wins) vs b6lr 0.456 on the same
4 seeds. No effect so far; the GRU trained on v3 traces is lower (0.372). Final call when seeds 5-6 finish.

## H17 spec: vision perception (pixels -> situation)
Data: the arena renders each 0.2 s frame at 320x180 with engine labels (projected boss / player / boss-weapon boxes,
boss move and time into it, distance, my bearing, threat = I am hit during the next 0.3 s); scripts/vision_data.py.
Train seed 1 fights, test seed 2 fights (different fights). (a) YOLOv8n fine-tuned for boss / player / weapon boxes:
report mAP50 per class and ms per frame (scripts/vision_yolo.py). (b) a 5-layer CNN on 3 stacked frames predicting move,
move clock, distance, bearing and threat (scripts/vision_threat.py): report vs trivial baselines and ms per frame. Fight
700 threat labels are void (logged only on captured steps; fixed from fight 701). Then (c) the planner plays from the
vision outputs instead of told state; success = keeps >= 75% of told-state damage on fresh fights.
Zero-shot check on real Elden Ring frames (OWLv2, scripts/owl_detect.py): finds Margit (0.55) and the player's sword,
misses the player body, takes a HUD flask icon for a sword on a Godrick frame; ~20 s per frame on this CPU, so
open-vocabulary detection is a labelling tool, not a perception loop.

## H18 spec (written before any run): affect and motor noise
Players who were just hit play scared: they roll earlier and more and stop attacking for a moment. LP_TILT=g: an
arousal state z jumps by 1 per hit taken and halves every 3 s; risk weight x (1 + g z), and the roll cutoff is relaxed
by 0.15 s x min(z, 1) x g (panic rolls). LP_JITTER=p: a button press slips by one 0.1 s step with probability p (human
timing variability ~50-100 ms). Protocol: b6lr models, 3 seeds x 10 fresh fights (k0 400) as H8's b6lr_ev, with
g = 1, p = 0.1. Report damage, wins and the seven human-gap features vs pros and regular players (H16). Success:
human gap to regular players lower than b6lr_ev without losing more than 0.05 damage.

## H17b first numbers (2 fights train, 2 fights test; small)
Pixels-to-situation CNN (3 stacked 160x90 frames, 3.7 ms/frame on CPU): threat AUC 0.80 (hit within 0.3 s, 1.2% base
rate), bearing error 5 degrees, boss move 51% vs 45% majority, distance error 1.14 m vs 1.33 m for the mean, move clock
no better than the mean. Threat and bearing are readable from pixels already; move identity and its clock need more
data and a pretrained backbone. More fights are being rendered.

## H19: visual LLM critic (Aryan, Dec 1: "the bot sticks close to the wall all the time, a pro would never do that,
an LLM should catch that")
The text critic only ever saw per-step numbers (distance, bearing, inputs), so arena position was invisible to it.
scripts/llm_visual_critic.py shows Claude 12-frame contact sheets of the agent's fight next to sheets of four pro
Elden Ring fights and asks for the visible differences, ranked, each with a concrete fix. On the best win (seed 1500)
it scores the agent 3/10 and ranks: 1 pinned against the wall in 8 of 11 combat frames, 2 glued to the boss (pros
cycle a 3-6 m neutral range and short bursts), 3 standing in front of the weapon instead of the flank, 4 turtling,
5 framing (follows from 1-3), 6 healing in melee range (results/critic/win1500.json). Wall-hugging is now measured
(humanlike.py: wall_frac = time within 2 m of the wall, pinned_frac = cornered with the boss between me and the centre)
and penalised in imagination (LP_WALL: cost per metre past 9.5 m from the centre). Every behaviour change is now scored
by this critic against the pros as well as by the numeric human gap.

## Bug found Dec 1 (affects runs since the H15 commit): per-fight refresh skipped
The H15 change put `wm.cur = None; wm._press = None; wm.refresh()` at fight start under `if GM is not None`, so it only
ran with LP_GRU. Consequences: (1) from-scratch runs without ToM or GRU crash at the first planner fight (none of the
queued strategist / Thompson / pro / rule-2 / reaction-delay runs had started, so nothing was lost); (2) H11's ToM arm
refreshed its tables every 10 boss moves (the ToM hook) while its baseline b6ac/b7ac (run before H15) refreshed once
per fight, so part of H11's early gain may be within-fight learning, not borrowed knowledge. Control H11c queued:
scratch agents with LP_REFRESH_N=10 (refresh every 10 boss moves, no library), same seeds; H11's verdict is
provisional until it is in. (3) The H18/H19 evaluations (loaded models) ran with tables frozen during evaluation;
they remain comparable with each other but not with the H8 b6lr_ev numbers. Fixed in godot_env/agent.py.

## H19 result: wall-hugging measured and fixed; H18 result: "tilt" hurts (b6lr models, 3 seeds x 10 fresh fights)
| | damage | wins | time within 2 m of wall | cornered | mean radius (arena 13.5 m) | dmg taken /min |
|---|---|---|---|---|---|---|
| baseline | 0.491 | 0/30 | **64%** | **60%** | 11.5 m | 64.7 |
| + wall cost (LP_WALL=4) | **0.534** | 2/30 | 27% | 27% | 9.1 m | 68.2 |
| + tilt + motor jitter (H18) | 0.354 | 2/30 | 63% | 60% | 11.4 m | 81.0 |
Aryan's eye was right: the agent spent two thirds of every fight against the wall, mostly cornered with the boss between
it and the centre (it backs off to "wait outside the boss's reach" and the arena edge is where backing off ends). A
cost on imagined end positions past 9.5 m from the centre halves wall time and also raises damage and gives the first
wins in this evaluation, so the wall was costing fights, not just style. H18 fails its criterion: scared play after hits
(higher risk weight, earlier rolls) plus 10% slipped presses loses 0.14 damage and takes more damage, not less, the
panic-roll part being exactly the early-roll error H7 already measured. Wall cost becomes default for new runs
(arena v2 training uses it); tilt stays off.

## H20 result: the "glued to the boss" critique is a camera illusion; bout mode as built starves attacks
Distance distribution while free to act (30 fresh fights each): baseline <2 m 3%, 2-3.5 m 13%, 3.5-6 m 59%, >6 m 26%.
The agent already holds the 3-6 m neutral band the visual critic asked for; the critic read "glued" from the lock-on
camera, where a 4 m gap with a 3.5 m boss looks like contact. Lesson: the visual critic is good at layout (walls) and
bad at depth; its distance claims must be checked against telemetry before acting. LP_BOUT (neutral 4.5 m, engage only
in a 1.2 s window after a boss attack) collapses damage to 0.07 (punish rate 3%): from 4.5 m the window closes before
the knight arrives. Bout mode stays off; if revisited, the engage trigger must anticipate the recovery (start closing
during the boss's last swing), which is what pros do.

## Arena v2 (Aryan, Dec 1: "the Godot boss is clunky and not souls-like; try other free alternatives")
Candidates fetched (all free): Cat's Godot 4 Souls-like Template (public domain, CC0 assets: humanoid rig + 80 souls
animation clips incl. 45-degree rolls, slashes, heavy swings, uppercut, spin, parry, guard, hurt, death; castle tile
textures), Snaiel's Godot 4 third-person combat prototype (MIT code but Mixamo animations, needs Blender import: not
used), SoulsLikeDemo (older copy of Cat's), Quaternius Universal Animation Library 1+2 (CC0; kept for more moves).
Non-Godot options (SoulsGym / DSLE) need an owned copy of a FromSoftware game, which is ruled out.
godot_arena2/ keeps the whole fight logic and TCP bridge of the old arena and swaps the world: a full-size knight
(silver armour, sword + shield) against a 2x-scale helmed greataxe knight, souls clips aliased onto the fight logic's
move names (strike windows re-measured automatically from blade speed), cobble floor and brick courtyard
(ARENA_PROJECT=godot_arena2). Results, from scratch with the wall cost, 3 seeds x 60 fights on boss 6 rules: 63/180
wins in training; fresh evaluation (30 fights): 15 wins, damage 0.75, wall time 8% (vs 64% for the old agent in the old
arena), idle 21% (pros 21%, regular players 33%), punish rate 0.50, whiff rate 0.27 (high: the longer humanoid swings
miss more). The rule-based expert tuned for the old arena fails here (whiffs 94%), so v2 difficulty is calibrated on
the trained agent instead: boss 8 = boss 6 rules + 1.35x damage, 1500 HP, a delayed slice. Training on boss 8 started.

## H17a result: fine-tuned YOLOv8n finds boss, player and weapon from pixels (old arena; train seed 1, test seed 2)
mAP50 0.97 overall (boss 0.99, player 0.99, boss weapon 0.93), mAP50-95 0.71, 45 ms/frame on the loaded 4-core CPU
(6 epochs, 2.2k frames, labels free from the engine). Distance can be read off the two boxes. Next: the same data from
arena v2 (humanoids), then the planner acting on detector + threat-net outputs instead of engine state.

Arena v2 videos (fresh fights, boss 6 rules, agent trained 60 fights from scratch): two wins with 60 HP left
(videos/arena_v2_fresh_win_A.mp4, _B.mp4). Boss 8 training (harder): 38 wins in the first 138 fights over 3 seeds.

## H21 spec (written before any run): an environment that punishes point-blank play (v2 boss 9)
The visual critic's "glued to the boss" claim was false in the old arena (3% of time < 2 m) but TRUE in arena v2: the
v2 agent spends 54% of its free time within 2 m and wins by trading (light attack 35% of all frames, critic 3/10 on a
fresh win, results/critic/v2_winA.json). Real souls bosses make standing under them costly (kicks, stomps, AoE).
Boss 9 = boss 8 + a stomp shockwave whenever the player has stayed within 2 m for ~1 s (70% chance at the next choice).
Protocol: from scratch, 3 seeds x 60 fights, compare with boss 8 (same rules minus the stomp). Report the distance
distribution, punish rate, damage, wins, and the visual critic score on a fresh win. Prediction: time < 2 m falls below
30% and the critic score rises; damage may fall.

## H17c result: boss-pose crops + box geometry make pixels useful (old arena, same split as H17b)
| | H17b full frame | H17c + 64x64 boss crops + box geometry | trivial baseline |
|---|---|---|---|
| boss move accuracy | 0.51 | **0.73** | 0.45 (majority) |
| time into move, MAE | 0.95 s | **0.52 s** | 0.87 s (mean) |
| distance MAE | 1.14 m | **0.64 m** | 1.33 m |
| bearing MAE | 5.2 deg | **3.2 deg** | |
| threat AUC (hit within 0.3 s) | 0.80 | **0.88** | 0.5 |
6.2 ms/frame on CPU (scripts/vision_threat2.py). Seeing the boss's pose at resolution is what matters: move and clock
are now readable, which is the precondition for the planner acting on pixels.

## H22 result: learning my own reach (arena v2, a2b6 models, 3 seeds x 10 fresh fights)
The told reach (2.2 m, from the old knight) is wrong for the humanoid sword: 66% of swings started at ~2 m whiffed.
LP_REACH_LEARN: reach = the farthest 0.25 m bin where at least half of my light attacks landed (>= 6 tries), learned
during play from the tries log. Whiff rate 0.27 -> **0.055**, wins 15 -> **20**/30, damage 0.75 -> 0.86, punish rate
0.50 -> 0.59; damage taken unchanged (91 -> 94/min). A body-schema parameter learned from experience instead of told:
this is the default for new arena-v2 runs from here (the boss 8/9 comparison keeps the old setting for consistency).

## H23 first result: dropping pixel perception into a planner trained on engine state fails
b6lr2 models (old arena), 3 seeds x 4 fresh fights, same fight seeds: told state damage 0.55 (0 wins, 4 timeouts close
to winning), vision (detector + pose net + geometry distance) damage **0.02**. Criterion (>= 75% of told) fails by a
mile. Diagnosis in progress: in a scripted approach the geometric distance read 2.6-5.0 m when the true distance was
1.8 m (the lock-on camera pulls back as the knight closes in, so box size barely changes with distance, and the
training frames had only 18% under 3 m), so the reach filter (no swings beyond 2.2 m) blocked nearly every attack.
Control running: same with the reach filter off. The deeper issue is distribution shift: the world model's hit tables
were learned on exact move labels and clocks, then fed 73%-accurate labels and +-0.5 s clocks. The human-like fix is to
learn the tables from the perceived stream itself (train with vision from scratch), which is next.

H23 control (reach filter off, LP_REACH=0): damage 0.03, 12/12 deaths. The reach filter was not the cause; the
planner cannot act on the perceived stream it was not trained on. Next for H23 is training with vision from scratch.

H21 boss 8 vs boss 9 fresh evals (a2b8/a2b9 models, 10 fresh fights per seed; 2 of 6 runs lost to Godot crashes):
boss 8 dmg 0.46 / 0.61 (1, 3 wins), boss 9 dmg 0.88 / 0.38 (7, 0 wins). Too noisy to separate, and superseded by H24.

## H24: the boss could not hit a player standing close (Aryan, Dec 1), now fixed as boss 10
Aryan, watching the videos: "the bosses just dont hit the player if its too close, so they just crowd alongside the
boss and dont get hit somehow. they also roll really late. the llm should catch things like this".
**Probe** (scripts/hit_probe.py, new `probe` command in the arena): the boss does one move at a standing player placed at
9 distances x 8 bearings; did it hit? Boss 9 (blade segment = the axe mesh's long axis from 20% of its length to the
tip, radius 0.6 m):
| move | hits within 2 m | hits overall (of 72) |
|---|---|---|
| slice (in 5 of 7 close strings) | **0/32** | 23 |
| spin (uppercut clip) | **0/32** | **0** |
| stomp | 24/32 (missed behind) | 52 |
| chop, stab, leap, whirl | 32/32 | 71-72 |
The bodies-don't-overlap rule keeps the player at 1.6 m, which is *inside* the 2x-scale boss's swing arc: the blade
passes outside the player while the haft and arm, which were not hitboxes, pass through. Point-blank immunity.
**Measured exploit** (same a2b9 models, 3 seeds x 8 fresh fights, new trace fields: `strike_in` = seconds until the
swing becomes active, from the engine): on boss 9 the agent spent **58.5%** of its time within 2.2 m, 66% of the damage
it took was taken there, median roll lead 0.10 s, **39% of rolls late** (pressed after the blade started moving), 17%
early; 10/24 wins, damage 0.67.
**Boss 10** = boss 9 + souls hitboxes: a capsule from the elbow through the grip to the axe tip (forearm and haft hit
too), swept between frames (3 interpolated poses, so a fast swing cannot skip over the body), the stomp's shockwave
centred on the boss's feet, the uppercut clip replaced by a wide horizontal sweep (SlashH_R2L at 0.55x, ~1.4 s), and
the boss-8 damage multiplier x1.35 removed (it compensated for misses). Probe: every move hits a standing player at
every distance up to 5 m and every bearing (504/504 minus 1).
Same a2b9 agent vs boss 10 (still with x1.35): **0/24 wins, damage 0.05**, damage taken 425/min, 40% of time within
2.2 m. The old policy was built on the safe pocket. Training on boss 10 (3 seeds x 40 fights from the a2b9 models)
running, with and without the coach below.

## H24 coach: an LLM critic whose advice the player tests (godot_env/llm_coach.py, LP_COACH=N)
Aryan: "the llm critic should be more versatile it cant just flag a few things and its comments should be integrated
intelligently by the player". Earlier critics picked dials from a menu (H12) or wrote prose that I turned into code
(H19). Now:
1. Every N fights the coach reads a replay digest: one record per boss swing (where I stood at its start and strike,
   what I pressed and when relative to the true strike, the result: hit / dodged / blocked / no contact, flagging
   "no contact although I stood within 2.5 m at the strike"), roll-timing histogram and catch rates, roll directions,
   time and damage by distance band, wall time, action mix, attack outcomes (landed / whiffed / hit back), heals, and
   the pros' values. No checklist: it is asked for every difference from a strong human in any category, and for
   problems with the game itself.
2. Advice comes back as rules in a small language the planner executes: conditions on what the player perceives
   (distance, boss move, attacking, the player's own estimate of time to strike, HP, stamina, near wall, behind the
   boss, boss HP) -> prefer / avoid action kinds (roll toward / side / away, attack, guard, heal, approach, back off,
   strafe), weight 1-3. The planner adds +-w x 1.5 x trust to the imagined value of matching actions: a soft prior
   that bends choices without overriding the world model.
3. Trust is learned: each fight each rule is on with probability P(rule helps) (Thompson sampling; reward = damage
   dealt + 0.3 x HP left; a Gaussian posterior on reward(on) - reward(off)); rules with P(helps) < 0.1 after >= 4 on
   and 3 off fights are retired; the coach sees every rule's measured effect at the next review and can retire or
   replace it. Advice is a hypothesis tested like any other.
Smoke test (2 fights on boss 10): it found the timing problems unprompted (2 rolls >0.6 s early, 1 late), heals inside
reach, the 2-3.5 m band where all the damage came from; wrote 6 rules (roll toward/side when the swing is 0.08-0.32 s
away and within 4 m; no rolls more than 0.45 s early; no heals within 4.5 m; ...), and under game issues questioned
whether boss 10's damage per hit (28-71) leaves room to learn: that is why the x1.35 multiplier was removed.
**Visual coach v2** (scripts/exchange_sheets.py + llm_visual_critic.py): exchange sheets with 5 telemetry-stamped
frames from 0.6 s before a swing's strike to 0.4 s after, chosen by interest (hits taken, swings at < 2.5 m with no
contact, rolls); same open-ended prompt; the output rules can be loaded into the coach (LP_COACH_RULES) and are tested
the same way.

## H25: versatile across embodiments (Aryan, Dec 1)
Player bodies in arena v2 (`emb=`, ARENA_EMB): knight (default), duelist (short blade x0.7, attacks x1.35 faster,
damage x0.6, longer roll i-frames 2-16, longer roll), greatsword (blade x1.75, attacks x0.72, damage x1.8, i-frames
3-12, short heavy roll, slow walk, stamina x1.4), giant (body x1.3 so a bigger hurtbox, blade x1.25, i-frames 2-12).
The planner already learns its body's movement, roll displacement and reach (H22) from experience; the one told
fact left, the roll's invincible frames (1-14), is now learned too (LP_LEARN_IFR): every swing that passes through me
mid-roll (dodged) or hits me mid-roll marks that roll frame; window = the dodged frames, trimmed by later hits.
Test (pending): the same agent across the four bodies, against boss 10, with and without learned i-frames.

### H24 visual coach v2 test: does it catch the safe pocket by itself?
Input: one whole-fight contact sheet from arena v2, 2 pro sheets, and 8 exchange sheets cut from a 90 s boss-9 fight
(the old hitboxes). The pocket was not mentioned in the prompt. Result (results/critic/v2_b9old_exch.json, 10 issues,
7 game issues, 8 rules). Its first game issue: "Exchange 1 (boss slice, 1.8 m) and exchange 2 (slice, 1.7 m) show the
axe sweeping through or just beside the player model with no contact and no roll ... the sweep reaches the player's
position visually yet does no damage". Further down: "a player hugging the boss's body is never shown being hit, so
close range may be a safe zone; the boss has no close-range attack or body push". The player issues include rolls
0.73 s and 1.10 s early, trading light attacks into the swing, and guarding after the hit. v1 (whole-fight sheets
only, 6 issues max) had flagged none of these.
It also found a telemetry bug: after a dodged swing, strike_in shows +99 while the boss is still in its finishing pose.
This is the attack-to-idle hand-off. The boss is not in "attack" during its recovery, so this is cosmetic.

### H24 transfer pilot: boss-9 models trained 40 more fights on boss 10, coach vs no coach (3 seeds each)
Both arms: damage 0.09, 0 wins. Fights last ~15 s. The agent still spent 49% of its time within 2 m. The coach
(results/coach/godot_a2b10c_train_s3.jsonl) found why from the replay digest: "two slices record d_strike null ... the
estimate of strike time appears unavailable for fast slices, so rules with strike bounds on slice never fire". The
boss-9 world model learned that the slice never connects, so it has no strike time for it. That is the safe pocket
inherited as a belief, and 40 fights of count-based evidence do not overturn hundreds of earlier ones.
The coach also flagged the stomp's telegraph. Measured, it is 0.19-0.26 s from the first frame, which nobody can react
to (the slice is 0.56-1.0 s, the chop 0.74-1.7 s). The boss-10 stomp is now at 0.5x speed (~0.4 s).
I fixed two flaws in the coach loop. It retired rules after one fight on, so retirements are now honoured only after
3 fights on and 3 off. The prompt now says that effects are noisy and that rules which never fire need their
conditions fixed.
Next: train from scratch on boss 10 (3 seeds x 60 fights), with the coach vs without.

## H26: beliefs that can be overturned (Aryan, Dec 1: "minor changes in the boss's moveset shouldn't mean it gets
## no damage or wins. if this happens change the model and learning architecture")
Diagnosis of the 10/24 -> 0/24 collapse: the hit model is a count table per (move, clock, distance, bearing) that never
forgets and is refreshed only between fights. Hundreds of boss-9 slices that missed at 1.6 m outvote a handful that
hit, and the agent keeps standing there for the rest of the fight.
Change (LP_ADAPT=1): Pearce-Hall associability per move (alpha tracks |outcome - predicted p|). A confident wrong
prediction (surprise > 0.7) discounts that move's evidence by (1 - alpha), at least to 30%, and refreshes its table
mid-fight. Surprises across >= 3 moves within the last 6 trigger a change point: the boss as a whole changed, so every
table is discounted to 60%. Recency weighting (x0.97 per fight) and an optional caution bonus where evidence is thin
(LP_ADAPT_UNC: Beta upper quantile).
Result, boss-9 models -> 40 fights on boss 10 (3 seeds):
| | damage first 10 | damage last 10 | fight length (steps) |
|---|---|---|---|
| old architecture | 0.076 | 0.115 | 257 |
| ADAPT + caution (UNC=1) | 0.027 | **0.000** | 1043, rising to timeouts |
The agent stopped dying quickly but also stopped attacking. Once every table was discounted, every cell near the boss
was uncertain, so the cautious estimate made everything look dangerous. Flexible beliefs alone gave a coward, not
intelligence. A no-caution arm (UNC=0) is running.

## H27: read the weapon, not the move label (LP_GEOM=1)
The deeper problem is that a per-move table cannot generalise: a changed move must be learned again, one hit at a
time. A human reads the swing itself. Two learned parts:
1. Weapon paths: every time the boss swings, record where its weapon (hand -> axe tip, from the boss's bones) is at
   each clock bin in the boss's frame, and how fast the tip moves. This is seen on every swing, hit or miss.
2. Contact model, shared by every move and boss: online logistic p(hit this step | closest approach of the weapon
   segment to my body, tip speed), trained on every vulnerable step.
Imagination blends each move's own table with the geometric prediction, weighted by the cell's direct evidence n:
p = (n * p_table + 10 * p_geom) / (n + 10).
3-fight smoke test (boss-9 model on boss 10): the geometric model learned from 350 steps. It predicts the slice hits
at 1.6 m and 2.5 m (0.92 at its swing bins; the boss-9 table said ~0). Before and after the swing it predicts ~0,
which is the punish window, and idle and walk read as safe. A changed move needs its weapon path seen once.
Running: boss-9 models -> boss 10 with GEOM, and with GEOM + ADAPT (3 seeds x 40 fights). Robustness benchmark on
boss-9 variants (ARENA_VAR=1..3: each move's speed x0.8-1.25, lunge x0.7-1.4, damage x0.8-1.2, delays changed,
strings reversed or extended) running for the old and the ADAPT arms; GEOM to follow.
Fairness note: a scripted player with oracle timing (scripts/oracle_v2.py) survives boss 9 well but deals little to
either boss (0.05). The script punishes too rarely to test fairness, so the probe is inconclusive and needs work.

### H26/H27 results (boss-9 models -> 40 fights on boss 10, 3 seeds; damage = mean over 10 fights)
| arm | first 10 | last 10 | wins | mean fight steps |
|---|---|---|---|---|
| old architecture | 0.076 | 0.115 | 0 | 257 |
| ADAPT + caution | 0.027 | 0.000 | 0 | 1043 |
| ADAPT, no caution | 0.077 | 0.074 | 0 | 357 |
| GEOM | 0.018 | 0.002 | 0 | 455 |
| GEOM + ADAPT (92 fights, cut by a restart) | 0.014 | 0.000 | 0 | 363 |
All negative. A 2-fight trace of the GEOM agent shows zero attack presses, guard in 47% of steps, and a mean distance
of 5.2 m. Its danger map is right (H27 smoke test), but the planner's value (damage dealt - risk x damage taken,
minus costs and spacing terms) then finds guarding at range best, and the agent bleeds chip damage until it dies.
The robustness baseline on boss-9 variants (agent learning during 10 fights, 3 seeds; original boss 9: damage 0.67,
10/24 wins):
| variant | old | ADAPT + caution |
|---|---|---|
| 1 | 0.20 (0/30) | 0.04 |
| 2 | 0.49 (5/30) | 0.08 |
| 3 | 0.20 (0/30) | 0.06 |
This is Aryan's point in numbers: small moveset changes cut damage by 30-70%. Changing beliefs alone does not help,
because the decision rule on top is fragile. A smoke test scored the planner's chosen-action value against the
return it actually got over the next 1.5 s: rms error ~190 HP, against ~100 for a 2-fight TD learner.

## H28: train on many bosses, not one (domain randomisation, ARENA_VARMIX=1)
Humans meet a new boss having fought dozens. The arena now draws a fresh variant every fight (reset carries var;
variants >= 100 for training; 1-99 held out). Test: a2b9 models + 40 randomised fights, then 10 fights on each of the
held-out variants 1-3 and the original, against the same models without randomised training.

## H29: dual system, a habit learner arbitrated by reliability (arena3d/habit.py, LP_HABIT=1)
Model-based planning alone has no way to notice that its value is miscalibrated. A model-free system (Daw, Niv & Dayan
2005) runs next to it: linear SARSA(lambda) over features that name no move (distance band x swing phase, where the
swing phase comes from my own strike-time estimate: no swing / > 0.6 s / 0.3-0.6 / < 0.3 / active or after; plus HP
and stamina flags), crossed with 11 action kinds. Reward per 0.1 s = damage dealt - risk x damage taken. Choice =
(1 - beta) x planner value + beta x habit value, with beta = e_planner / (e_planner + e_habit) from running mean
squared prediction errors (the planner's chosen value against the realised 1.5 s return; the habit's TD error), once
the habit has had 300 updates; beta is capped at 0.8. Running: boss-9 -> boss-10 transfer with the habit, and
randomised boss-9 training with the habit.

### H28 result: randomised training helps on held-out variants (a2b9 models, +40 fights; tests 10 fights x 3 seeds)
| boss-9 variant (never trained on) | before (a2b9) | + 40 randomised fights (a2b9dr) | + randomised + habit (a2b9drh) |
|---|---|---|---|
| 0 (original) | 0.49 (5/30) | **0.64 (9/30)** | 0.20 (0/30) |
| 1 | 0.19 (1/30) | **0.38 (4/30)** | 0.10 (1/30) |
| 2 | 0.40 (2/30) | **0.67 (5/30)** | 0.07 (0/30) |
| 3 | 0.25 (0/30) | 0.22 (0/30) | 0.06 (0/30) |
Randomised training raises damage on unseen variants (per seed, v1: 0.19 -> 0.38 / 0.21 -> 0.55 / 0.18 -> 0.19; v2: all
three seeds up). Wins rise from 8/120 to 18/120. Variant 3 is still hard for every arm. Caveat: the randomised arm also had
40 more fights of training, so a control (40 more fights on the original boss only, a2b9more) is running with the same
tests.
**H29 result (negative):** the habit took control (beta at its 0.8 cap in every seed) and damage collapsed, both on the
variants (table) and in the boss-10 transfer (last 10 fights: 0.003 / 0.000 / 0.000). The arbitration compared mean
squared errors across systems whose scales differ: the habit predicts near-zero returns, so its TD error is small, while
the planner's value (with cost and spacing terms) is not a return prediction at all. Low error came from predicting
nothing, not from reliability. Next version: a bounded residual (the habit learns the gap between what the planner
expected and what happened, and corrects it by at most a fixed fraction), not a takeover.

### H25 result: one agent across four bodies (a2b9dr models trained as the knight; boss 9, 10 fights x 3 seeds, learning on)
| body | damage, told i-frames | damage, learned i-frames (LP_LEARN_IFR) | wins (told / learned) |
|---|---|---|---|
| knight (reference, H28 v0) | 0.64 | | 9/30 |
| duelist (short blade, fast, long roll) | 0.74 | 0.65 | 8 / 8 |
| giant (bigger hurtbox, longer arm) | 0.55 | 0.52 | 7 / 4 |
| greatsword (long, slow, short roll, i-frames 3-12) | 0.33 | 0.42 | 4 / 5 |
The agent transfers to new bodies without retraining. Movement, roll displacement and reach are learned from
experience (H22), so it degrades gracefully, and it does worst on the body whose timing differs most (the
greatsword's slow swing and short, late i-frames). Learning the i-frames helps exactly there (0.33 -> 0.42) and costs a
little on the duelist, whose i-frames are longer than the told window, so the told window was already safe. At 30 fights
per cell these differences are within noise. A second test will train across bodies (randomised like H28) and test on
a held-out body.
Control for H28 (40 more fights on the original boss only): training damage 0.54 -> 0.62 (31 wins in 120). Its
held-out variant tests are running; that comparison decides whether randomisation, rather than extra practice, made
the difference.

### H28 control: most of the gain was extra practice
| variant | a2b9 | + 40 fights original boss (more) | + 40 randomised fights (dr) |
|---|---|---|---|
| 0 | 0.49 (5/30) | 0.59 (8/30) | 0.64 (9/30) |
| 1 | 0.19 (1/30) | 0.34 (2/30) | 0.38 (4/30) |
| 2 | 0.40 (2/30) | 0.54 (8/30) | 0.67 (5/30) |
| 3 | 0.25 (0/30) | 0.18 (0/30) | 0.22 (0/30) |
Randomisation adds only a little over plain practice (+0.03 to +0.13 damage, within noise at 30 fights). I am not
claiming H28 as a win. Habit v2 (bounded residual) trained on randomised variants: 0.30 -> 0.41 over 40 fights,
against 0.34 -> 0.52 for randomisation alone. Not better.

## H30: why variant 3 beats every arm, and perceiving tempo (LP_TEMPO=1)
Variant 3 (via a new analysis-only `info` command): the whirl runs at 0.73x instead of 0.9x, the stab is faster
(0.97x) with a shorter delay, the chop is faster, and the leap gains a delayed wind-up. In a 4-fight trace, the whirl
accounts for 10 of 15 hits from just 6 whirls (1.7 hits per whirl, multi-hit loops), against 0.25 hits per whirl on
the original boss.
Cause: the world model keys hit tables to the animation clock, but imagination advances that clock one unit per step,
as if every move ran at 1x. Converting "time to strike" to seconds made the same assumption. Recorded past instances
carry the old tempo. A slower whirl therefore lands later than the agent imagines: it rolls early, the i-frames run out,
and the loops catch it. The agent remembered timings instead of watching the swing.
Change: perceive tempo. Each move's clock rate is read live from its own clock over the last few steps, with holds
excluded and a fallback to the move's recent rate. Imagination advances the current swing at that rate, and every
strike-time estimate (the roll cutoff, the coach and habit features) divides by it. A 20% slower swing is seen as slower
within 0.2 s of its start, with no new hits needed. Test on the held-out variants running (a2b9dr models).

### H30 result: perceiving tempo did not fix variant 3 (a2b9dr models, 10 fights x 3 seeds)
| variant | dr | dr + tempo |
|---|---|---|
| 0 | 0.64 (9/30) | 0.49 (9/30) |
| 1 | 0.38 | 0.38 |
| 2 | 0.67 | 0.60 |
| 3 | 0.22 (0/30) | 0.24 (1/30) |
Negative. The rest of the planner (the roll cutoff, recorded instance durations, cost weights) was tuned around the
old biased clock, so fixing one estimate breaks the balance elsewhere.

## H31: change the decision core. A generalist that reads the swing (scripts/rl_generalist.py)
Five patches to the model-based planner (H26-H30) did not make it robust. The common cause is structural: decisions
rest on per-move tables keyed to move labels and clocks, combined by hand-weighted costs and a dozen gates, all tuned
on one boss. Change one thing and the balance tips. Aryan's instruction was to change the model and learning
architecture, so the decision core is now replaced:
- **Perception without labels:** what a player sees in the lock-on view. The boss's head, hands, feet, chest and weapon
  base and tip relative to me (forward, side, height), the velocities of the hand and weapon, the boss's facing,
  shockwave fronts, my state and its timer, stamina, HP, flasks, boss HP, phase, distance to the wall. Four steps are
  stacked (0.4 s of motion). A re-timed or re-ordered move is still the same picture.
- **Experience across many bosses and bodies:** 4 parallel arenas (2x boss 9, 2x boss 10). Every episode is a fresh
  random variant, and the body cycles through knight, duelist and greatsword. Held out: variants 1-3 and the giant.
- **Learning from outcomes:** PPO over 54 actions every 0.1 s. Reward = 10 x boss HP fraction removed - 6 x my HP
  fraction lost, +3 for a win, -1 for a death. No hand-weighted costs or gates.
Throughput 1,600 steps/s on 4 cores (restarting each arena every 150 episodes rather than 20 tripled it), so 8M
steps take ~1.4 h. The planner's cognitive parts can return around this core later: the LLM coach's rules as action
priors, the footage style prior as a KL term, ToM as an auxiliary prediction.

### H31 gen1 result (negative): PPO learned to run away
5.5M steps on boss 9/10 variants: damage fell from 0.08 (random play) to ~0.001, and timeouts replaced deaths. With
-6 per HP fraction lost, +10 per boss fraction removed and nothing for a timeout, staying away dominates. gen2 changes
the reward (+20 per boss fraction, a timeout costs -3 like a loss, win +5, death -2) and the curriculum: variants of
bosses 6, 8, 9. Boss 10 is out until something is shown to win it. After 0.2M steps gen2 is at 0.40 damage and 10 wins
in the last 60 episodes.

## Outside review (Dec 2), items acted on
1. **Fairness oracle:** it now punishes true recovery windows (active windows from the `info` command). It still deals
   only 0.07 (boss 9), 0.26 (boss 6) and 0.10 (boss 10), and it is weaker than the planner on boss 9 (0.49 to 0.67), so it
   is no ceiling. A scripted oracle is the wrong tool here. Boss 10's winnability will be judged by the best learned
   agent instead, and boss 10 is out of the RL curriculum for now.
2. **Imagined guarding was free (LP_GUARDST=1):** blocks now cost stamina in imagination (1.3 x damage, as in the
   game), and an empty bar breaks the guard (full damage after that). Value error split by action kind (boss 9, a2b9_s1,
   6 fights, the planner's chosen value against the realised 1.5 s return):
   | | rms error, all | guard | attack | approach | roll toward |
   |---|---|---|---|---|---|
   | before | 171 HP | 92 | 86 | 121 | 161 |
   | guard costs stamina | **58 HP** | 59 | 69 | 81 | 71 |
   The same 6 fights: damage 0.36 -> **0.87**, wins 0 -> **2**. A big effect from a 6-fight pilot, so it is being
   replicated (3 seeds x 10 fights on boss 9 and variants 1-3; 3 seeds x 40 fights on boss 10).
3. Stamina regen while guarding is already 15/s, against 45/s otherwise; unchanged.
4. H29 arbitration compared errors on different horizons, as the review says. The habit line is parked in favour of H31.
5-8 (held-out variants beyond the training range with CIs, pose-net keypoints in place of engine bones, Bayesian
online change-point detection, a blind test of the visual coach with planted bugs): queued. The planted bugs are in
the arena (`bug=`: pocket, noiframe, slide, heal).

### Guard-stamina fix, replicated (a2b9 models, boss 9, 10 fights x 3 seeds, 95% bootstrap CIs over fights)
| variant | before | guard costs stamina |
|---|---|---|
| 0 | 0.49 [0.37, 0.60] 5/30 | 0.60 [0.48, 0.72] 7/30 |
| 1 | 0.19 [0.13, 0.27] 1/30 | 0.20 [0.14, 0.28] 0/30 |
| 2 | 0.40 [0.29, 0.50] 2/30 | 0.46 [0.36, 0.57] 1/30 |
| 3 | 0.25 [0.19, 0.33] 0/30 | 0.29 [0.22, 0.37] 0/30 |
| boss 10 transfer, last 10 of 40 | 0.115 | 0.129 |
Small and consistent (+0.01 to +0.11 in every cell), with all CIs overlapping. The 6-fight pilot (0.36 -> 0.87) was
mostly luck. It stays on as the planner default because it makes imagination match the game, but it does not solve
robustness.
Beyond-range variants added for the review's extrapolation test (9001: every swing x1.4 faster; 9002: x0.7 slower;
9003: the boss's strings rebuilt from random moves). Planner runs on these and on the giant body are underway.
gen2 at 1.4M steps: 0.55 damage, 22 wins in the last 60 episodes, across mixed variants and three bodies.

## H31 result: the generalist is robust where the planner breaks
gen2: PPO with the fixed reward, 6M steps (19.5k episodes, ~2 h on 4 cores), on random variants of bosses 6, 8 and 9,
knight / duelist / greatsword. Training damage went 0.13 -> 0.82, with 45 of the last 60 episodes won. Held-out test:
frozen policy, 10 episodes x 3 seeds per cell. The planner (a2b9 + guard fix) keeps learning during its test fights.
| test (none seen in training) | generalist (gen2) | planner |
|---|---|---|
| boss 9, original | 0.62 (14/30) | 0.60 (7/30) |
| boss 9, variant 1 | **0.71 (15/30)** | 0.20 (0/30) |
| boss 9, variant 2 | **0.65 (6/30)** | 0.46 (1/30) |
| boss 9, variant 3 (slow multi-hit whirl) | **0.47 (5/30)** | 0.29 (0/30) |
| boss 9, all swings x1.4 faster (beyond training range) | **0.66 (6/30)** | 0.38 (0/30) |
| boss 9, all swings x0.7 slower (beyond range) | 0.53 (5/30) | 0.53 (6/30) |
| boss 9, strings rebuilt from random moves | **0.52 (7/30)** | 0.36 (0/30) |
| boss 9, giant body (held out) | **0.73 (14/30)** | 0.36 (1/30) |
| boss 10 (unseen boss, souls hitboxes) | 0.18 (0/30) | 0.11 (0/120) |
The planner loses up to 70% of its damage when the boss changes. The generalist loses at most ~25%, and an untrained
body costs it nothing. The architecture change Aryan asked for did what the patches could not: perceive the swing,
not its label, and learn from outcomes across many bosses.
Caveats. (1) Data: the generalist used ~20k fights, against a few hundred for the planner. The planner is far more
sample-efficient, and a human needs a handful of attempts, so neither is human-like in that respect. (2) Boss 10 is
still not won by anyone: 0.18 is the best result so far. gen3 continues from gen2 with boss 10 in the mix (4M steps).
(3) Human-likeness of the generalist is not yet measured: videos, footage metrics and the coach come next.

## H31b: is the generalist human-like? No: it trades, and boss 9 let it (Dec 2)

Visual coach v2 on a gen2 fight (boss 9 variant 1, `results/critic/gen2_v1.json`): **human score 3/10**. Top issues: it
stands at point-blank range through wind-ups, rolls late or not at all, heals in range, attacks into swings, no change
of tempo. Game issues it raised: body overlap, a floor debug arc, the sheet mixing two resets.

Telemetry check (`rl_generalist.py --eval ... --trace`, new `scripts/style_metrics.py`, 20 fights per cell, near swing =
boss strike with me within 3 m):

| agent / boss (var 1) | dmg | wins | trade (attacking or healing <0.6 s before strike) | hit | dodged | roll lead (s) | heals in range |
|---|---|---|---|---|---|---|---|
| gen2 / boss 9 | 0.68 | 11/20 | 0.79 | 0.27 | 0.15 | 0.04 | 0.58 |
| gen2 / boss 10 (souls hitboxes) | 0.16 | 0/20 | 0.74 | **0.75** | 0.16 | 0.10 | 0.78 |
| planner a2b9dr / boss 9 v0 | | | 0.59 | 0.12 | 0.23 | 0.06 | 0.60 |
| pros (footage) | | | low: punish after strings | | | 0.10-0.30 | at range |

Reading: gen2 trades about 3 of 4 near swings. On boss 9 that pays, because only 27% of those swings connect (the lax
hitboxes Aryan saw: the H25 probe found slice 0/32 within 2 m). On boss 10, with real hitboxes, the same habit is hit
75% of the time and never wins. So gen2's "held-out" lead on boss 9 is partly an exploit of the training boss, not skill.
The reward made it worse: losing a full HP bar cost 6, dying cost 2, timing out cost 3, so a death was cheaper than a
timeout and trading heavies was nearly free.

Changes: (1) train only on realistic hitboxes (boss 10, with variant mixing); boss 9 and 8 are now out of training.
(2) a human-like risk weighting, `RL_KH=14` (full HP bar) and `RL_KDEATH=6` (death worse than timeout). Run gen4 = gen2
init, boss 10 only, 4M steps. Also fixed `exchange_sheets.py` missing a hit on the strike step (window started one step
late). gen3 (boss 9/10/8 mix, old reward) stopped at 0.41M steps (`results/rl/gen3_partial.*`).

## Review item 8: blind test of the visual coach with planted bugs (Dec 2)

`scripts/blind_coach_test.py`: one planted bug per run (`ARENA_BUG`), boss 10, random letter codes so no file name
leaks the bug, the coach prompt stripped of example bugs (`--blind`), and a separate grader call that maps the coach's
"game issues" onto a menu of the four bugs without seeing the key. Bugs: **pocket** (no hit within 2.2 m), **noiframe**
(every other swing ignores roll invincibility), **slide** (boss lunges 3x as far), **heal** (flask heals nothing).

| run | renders | coach input | bugs caught | false alarms | control clean? |
|---|---|---|---|---|---|
| v1 | planner, 2 fights | frames only | 1/4 (noiframe), but it named noiframe in the control too, so 0 real | 3 | no |
| v1t | same renders | frames + telemetry digest | pocket | 3 | yes |
| v2 | generalist gen2, 3 fights | frames + telemetry digest | noiframe, heal | 1 (named pocket for slide) | yes |

Exposure matters. In v1 the planner never healed and never rolled through a no-iframe swing, so heal, noiframe and
control produced the same trace (310 identical steps): those bugs could not be found. Counting only exposed bugs,
**frames alone found 0 of 2 (pocket, slide), and frames + telemetry found 4 of 7 (pocket 1/2, noiframe 1/1, heal 1/1,
slide 0/2)** with 4 false alarms over 10 runs and both controls clean.

Two lessons:
1. **From frames alone the coach cannot find rule bugs.** With the pocket planted and the agent inside it 52% of the
   fight (0 hits from 16 swings at 1.5-2.2 m), it reported long-reach whirls and short wind-ups instead. Its issues
   read plausibly, but they are not evidence. Aryan's "the llm should catch things like this" needs numbers: a person
   notices "I stood there 16 times and never got hit".
2. Hence H24c, `scripts/telemetry_digest.py`, fed to the coach with `--traces`, plus the game's design rules: near
   swings by distance (swings, hit, dodged, blocked), rolls that overlapped a strike by roll frame, and HP before and
   after each uninterrupted flask. It caught the full pocket (0/16), noiframe (hits on frames 2-14) and heal (42 to 42),
   and it said which rules the footage never tested. It missed a partial pocket (gen2 hugs at the 1.6 m body limit,
   where stomps still connect: 13/62 hits vs 18/32 in the control; that needs a baseline to call). It also missed slide,
   because the digest has no boss displacement. Next: log boss position in traces, and give the coach a reference
   digest from an unbugged build.

Also seen in the v2 reviews, and these are real: hitstun chains (three hits from one opening), identical wind-up timing
on every swing at 1.6 m, and camera clipping into walls.

## H31c: gen6, a generalist trained on real hitboxes that dodges instead of trading (Dec 2)

Risk-weighted reward on boss 10 only, first attempts:
- gen4 (KH 14, death 6) and gen5 (KH 9, death 4, timeout 6) both **collapsed into fleeing** within 0.3M steps. gen5's
  snapshot kept about 8 m away, rolled 58% of steps and did 0 damage. Approaching costs hits before dodging is learned,
  so running away is a trap.
- gen6 = gen5 + a small reward per dodge or block through a swing (0.15, half for a block) and a small cost for staying
  beyond 5 m (0.005 per 0.1 s). From gen2, 4M steps, boss 10 with a fresh variant every fight. Training: damage 0.10 at
  the start, 0.58 at 1.2M, **0.80 with 29/60 wins at 4M** (gen2 never won on boss 10).

Style at 1.2M on held-out boss 10 variant 1, 12 fights: damage 0.49 (gen2: 0.16), **trade 0.19 (gen2: 0.74), hit by
near swings 0.16 (0.75), dodged 0.34 (0.16)**. Still not human: it rolls at the strike (median lead -0.02 s; pros
0.10-0.30 s), and 58% of heals happen in range.

gen6 final (4M steps), 30 fights per cell, `results/rl/eval/gen6.jsonl`. Style comes from `results/style/gen6_*.jsonl`.

| cell | dmg | wins | trade | hit by near swing | dodged |
|---|---|---|---|---|---|
| boss 10 v0 | 0.87 | 18/30 | 0.15 | 0.05 | 0.45 |
| boss 10 v1 (held out) | **0.90** | **18/30** | 0.17 | 0.05 | 0.43 |
| gen2 on boss 10 v1 | 0.21 | 0/30 | 0.71 | 0.70 | 0.22 |
| boss 10 v2 (held out) | 0.75 | 3/30 | 0.16 | 0.05 | 0.49 |
| boss 10 v3 (held out) | 0.84 | 16/30 | 0.16 | 0.07 | 0.48 |
| swings x0.7 slower (beyond range) | 0.92 | 24/30 | 0.05 | 0.02 | 0.46 |
| strings scrambled (beyond range) | 0.83 | 18/30 | 0.17 | 0.04 | 0.52 |
| **swings x1.4 faster** (beyond range) | **0.27** | **0/30** | 0.35 | 0.18 | 0.28 |
| giant body, v1 | 0.79 | 18/30 | 0.19 | 0.09 | 0.45 |
| greatsword body, v1 | 0.65 | 9/30 | 0.30 | 0.19 | 0.35 |
| duelist body, v1 | 0.62 | 3/30 | 0.09 | 0.03 | 0.48 |
| boss 9 v1 (other moveset, not trained) | 0.22 | 0/30 | 0.29 | 0.13 | 0.19 |

Reading:
- On real hitboxes, small moveset changes no longer break it (v0-v3, slower, scrambled: 0.75-0.92 damage, 3-24 wins).
  This is what Aryan asked for. The fix was in the learning signal (what a fight is worth) and the training boss, not
  in the network.
- Two failures remain:
  - Swings x1.4 faster (0/30). It rolls at the strike (median lead -0.06 s), so a faster swing lands before the
    i-frames start. Pros roll 0.10-0.30 s early, which is exactly the margin it lacks.
  - Boss 9, a different moveset it was never trained on (0/30). That is the "unseen boss family" problem.
- Still not human: heals in range 55-73%; rolls at the last instant.
- Next: widen the speed range in training (x0.6-1.5), add a cost for healing within reach of a winding-up boss, and run
  deaths-to-first-win on boss 9 with online fine-tuning.

## H31d: gen7 = gen6 + a wide range of swing speeds (x0.6-1.5 per move) + a cost for healing in range (Dec 2)

Init gen6, boss 10, `ARENA_WIDE=1`, `RL_KHEAL=1`, 4M steps (it crashed at 0.88M when the disk filled with movie frames,
then resumed from that checkpoint). Held-out cells use the normal-range variants 1-3, as before; 30 fights each.

| cell | gen6 dmg / wins | gen7 dmg / wins |
|---|---|---|
| boss 10 v0 | 0.87 / 18 | 0.89 / 18 |
| v1 | 0.90 / 18 | 0.85 / 18 |
| v2 | 0.75 / 3 | **0.80 / 17** |
| v3 | 0.84 / 16 | 0.80 / 19 |
| x0.7 slower | 0.92 / 24 | 0.97 / 26 |
| scrambled strings | 0.83 / 18 | 0.85 / 20 |
| x1.4 faster | 0.27 / 0 | 0.21 / 0 |
| x1.7 faster (new) | 0.08 / 0 | 0.06 / 0 |
| x0.5 slower (new) | 0.59 / 1 | 0.58 / 2 |
| giant / greatsword / duelist | 0.79 / 18, 0.65 / 9, 0.62 / 3 | 0.78 / 15, 0.68 / 5, **0.73 / 14** |
| boss 9 v1 | 0.22 / 0 | 0.29 / 0 |

Heals in range fell from 55-73% to 28-45%. But even with speeds up to x1.5 per move in training, **an all-moves x1.4
boss still beats it every time**, and so does an all-moves x0.5 boss. Its rolls stay pinned to the strike (median lead
-0.03 s), whatever the tempo. It seems to have learned a fixed pose-to-roll timing, not to read the swing.

H31e (running, gen8): give it **tau**, the time to contact (distance / closing speed) of the boss's hand, blade base and
blade tip. Lee (1976) showed people time interceptions and collisions from tau, an optical variable that stays correct
when an approach speeds up. It is label-free, so it works for any boss. New inputs start with zero weights on gen7.

H31e result (gen8 = gen7 + tau inputs, 3M steps): **null**. Held-out cells within noise of gen7 (v0 0.95 / 21 wins,
v1 0.82 / 14, v2 0.86 / 14, v3 0.80 / 15, duelist 0.87 / 14), and the uniformly faster bosses are still lost every time
(x1.4 0.19 / 0, x1.7 0.05 / 0). Rolls still sit at the strike. Time to contact is available to it, but it does not fix
the failure, so perception was not the bottleneck.

## H32: deaths to first win on an unseen moveset, learning online (review's ambitious item, Dec 2)

PPO keeps learning during play (`RL_FIXVAR` = one fixed boss, `RL_EPLOG` = per-fight log, 2 arenas, rollout 512).
Boss 9 v1 has a different moveset (slice / spin / ..., no stomp) and gen6-8 never trained on it (gen8 zero-shot: 0/30).

| start | seed | fights lost before first win | wins in last 60 fights (fights played) |
|---|---|---|---|
| gen8 | 1 | **10** | 47 (924) |
| gen8 | 2 | **5** | 45 (309) |
| gen8 | 3 | **35** | 36 (201) |
| from scratch | 1 | none in 502 | 0, damage 0.00 |
| gen8 on boss 10 x1.4 faster | 1 | none in 776 | 0, damage 0.27 to 0.37 |

On a new boss family, the pretrained generalist needs 5-35 deaths (median 10) and a few thousand steps of updates to
win, then wins 60-78% of fights. That is the range of a person learning an Elden Ring boss. From scratch, the same
learner does nothing in 500 fights. What carries over is the prior (spacing, dodging, punishing), not the moveset.

The uniformly x1.4 boss stays unbeaten even with 776 fights of online learning, and the duelist body (faster attacks,
longer i-frames) also scores 0/20 there. It may be beyond what the bodies can do (recovery windows shorter than any
punish). An oracle check on that variant is needed before calling it an agent failure.

## H33: the perception gap (review item 6), first step: a noise model of a pose detector (Dec 2)

`RL_PNOISE` (per-keypoint noise in m, growing with distance as sigma x (1 + d/5), plus a per-fight bias of the same
size) and `RL_PDROP` (share of frames where the detector fails and the last reading is held). This is a proxy for a
real arena-v2 pose net, not one: the H17c detector (old arena) had 0.64 m distance error. gen8 on held-out boss 10 v1, with 10% drops:

| keypoint noise | dmg | wins |
|---|---|---|
| none (exact bones) | 0.82 | 14/30 |
| 0.05 m | 0.65 | 5/20 |
| 0.15 m | 0.40 | 1/20 |
| 0.30 m | 0.32 | 0/20 |

Like the planner in H23, the generalist trained on exact state is brittle to perceived state. gen9 (running) trains
with sigma 0.15 m and 10% drops from gen8, the H23 lesson: learn from the stream you will see. After that, train a pose net
on arena-v2 renders and replace the noise model with its real errors.

H33 result: gen9 = gen8 + 3M steps with keypoint noise 0.15 m and 10% drops. 30 fights per cell, held-out variants,
`results/rl/eval/gen9_noise.jsonl` and `gen9.jsonl`:

| cell | gen8 dmg / wins | gen9 dmg / wins |
|---|---|---|
| v1, exact bones | 0.82 / 14 | **0.97 / 28** |
| v1, noise 0.05 | 0.65 / 5 of 20 | 0.95 / 24 |
| v1, noise 0.15 | 0.40 / 1 of 20 | **0.86 / 18** |
| v1, noise 0.30 (2x training) | 0.32 / 0 of 20 | 0.77 / 12 |
| v2, noise 0.15 | 0.75 / 7 | 0.80 / 8 |
| v3, noise 0.15 | 0.67 / 6 | 0.85 / 15 |
| v2 / v3, exact | 0.86 / 14, 0.80 / 15 | 0.85 / 13, 0.89 / 21 |
| **boss 9 v1 (unseen moveset), zero-shot** | 0.30 / 0 | **0.57 / 7** |
| x1.4 faster | 0.19 / 0 | 0.35 / 0 |

Training on the perceived stream closes most of the gap: at the training noise it keeps 64% of its exact-state wins
(gen8 kept 7%). It also makes the agent better without noise, and better on the moveset it has never seen (0 to 7 of 30
wins zero-shot). Noisy perception acts as a regulariser: it can't memorise exact poses, so it learns coarser,
transferable cues. That is a plausible reason human skill transfers across bosses.

x1.4 faster boss, extra online learning (`fast_s1b`, another 1M steps): damage rose to 0.56, then fell back to 0.14. No
win in about 1,950 fights in total. It is treated as beyond this learner for now.

## H31f: how human is gen9? (held-out boss 10 v1, keypoint noise 0.15 m)

Style over 20 fights (`results/style/gen9_b10v1_noisy.jsonl`): trade 0.30, hit by near swings 0.08, dodged 0.38,
**heals in range 0.15** (gen2 0.78, gen6 0.55-0.73; pros heal at range), roll lead 0.00 s (pros 0.10-0.30). The visual
coach, given telemetry (`results/critic/gen9_v1.json`), scores it **4/10** (gen2: 3). Its main complaints: rolls at
the last instant (hit for 34 at -0.01 s), some heals still in the boss's face, close defence mostly by guarding,
drifting to the wall, standing in the axe's line instead of the flank.

The coach flagged one possible game bug: "close hugging is almost immune (2 hits in 58 swings)". Per-move telemetry
over 20 fights says no. Within 2.2 m, 132 of 157 whirls were blocked and 151 of 157 stomps were dodged. Only spin rarely
connects with a rolling player (54 swings, 51 while rolling, 1 hit, 2 dodged), which fits a roll carrying the player
out of an uppercut's narrow arc. This is a false alarm, caught because the digest splits outcomes into hit, blocked and
dodged. The coach's game-bug claims need the same check as its distance claims (H20).

Remaining human-likeness gaps, in order: last-instant rolls, guard-heavy close defence, little use of the flank.

## H34: a real pose net for arena v2 replaces the guessed noise (review item 6, Dec 2)

Data: `scripts/pose_data2.py`. gen9 fights boss 10 in render mode, and every 2nd step saves the frame plus the 8
keypoints the generalist reads (6 boss bones + 2 blade points, egocentric) and the distance. 3 seeds x 5 fights =
6,313 frames. Labels come free from the engine. Net: `scripts/pose_net2.py`, a 5-layer CNN from scratch on 192x108
frames, 25 epochs on CPU, trained on seeds 1-2 and tested on seed 3 (`results/models/pose2.json`):

| | real pose net | H33 guess (sigma 0.15 x (1 + d/5) per axis) |
|---|---|---|
| keypoint 3D error, median / mean | 0.19 / 0.31 m | about 0.3 m at 2 m |
| per axis (forward depth / side / height) | 0.24 / 0.09 / 0.09 m | equal on all axes |
| by distance: <2.5 / 2.5-4 / 4-7 / >7 m | 0.23 / 0.42 / 0.55 / 1.27 m | grows 1 + d/5 |
| worst point | blade tip 0.61 m | not modelled |
| distance error | 0.18 m | |

The guess was the right size close in. The real errors are mostly in depth (along the camera axis, as expected for a
single camera), grow faster with distance, and are worst for the thin blade tip. `scripts/pose_err_model.py` turns the
held-out residuals into a noise model (std and bias per distance band, keypoint and axis; `RL_PMODEL`). Errors are
drawn i.i.d. per frame, which is harsher on velocities than a real net's correlated errors.

Under the measured pose-net error, 30 fights per cell (`results/rl/eval/pose2_model.jsonl`):

| | v1 dmg / wins | v3 dmg / wins |
|---|---|---|
| gen8 (exact-state training) | 0.62 / 8 | 0.64 / 9 |
| gen9 (noisy-perception training) | **0.91 / 22** | **0.76 / 17** |

So training on noisy perception carries over to the real detector's error: gen9 keeps 79% of its exact-state wins on v1.

**Closed loop** (`--posenet`): every step renders the frame, runs the pose net on it, and gives gen9 the net's
keypoints. Boss 10 v1, 2 fights per run:
- The first try lost all 6 fights (damage 0.49). The live keypoint error was 0.92 m mean, three times the test error.
  Cause: a resize mismatch. Training frames were 320x180 renders resized by PIL; the loop asked Godot for 192x108
  directly, which looks different enough to break the net.
- Matching the training pipeline (`PN_RESIZE`, now the default) brought the live error to 0.33-0.47 m mean (0.23-0.28 m
  median), in line with the test set. Then gen9 won **4 of 8 fights** (damage 0.69), `results/rl/eval/pose2_closed_resize.jsonl`.
- For comparison: exact bones 28/30, measured-error model 22/30.

The rest of the gap is likely temporally correlated error (a net that misreads one pose misreads the next few frames
too, which the i.i.d. model does not capture) and a small sample. Next: train gen10 with the measured error model plus
frame-to-frame correlation, then fine-tune in the closed loop (render mode runs at about 1 step/s, so only short
fine-tunes are affordable).

H34b: gen10 = gen9 + 2.5M steps under the measured pose-net error, with frame-to-frame correlation (measured: errors
0.2 s apart correlate at 0.23 on average, so they are mostly independent from frame to frame; per 0.1 s step rho = 0.48).
- Under the error model, boss 10 v1, 30 fights: gen10 0.87 / 20 wins, gen9 0.91 / 19. No difference.
- Closed loop with the real pose net, 3 runs x 2 fights: gen10 **4/6 wins, damage 0.86** (gen9 4/8, 0.69), live
  keypoint error 0.24-0.27 m (gen9's fights: 0.33-0.47 m). One gen10 run crashed. The samples are small, and the hint
  is that gen10 fights where the detector sees well (close, facing), not that it handles errors better.

## H35: a human reaction delay, and an internal forward model to beat it (Dec 2)

The coach's top complaint, from gen6 through gen10, is last-instant rolls (median lead 0.0 s). Only a zero-latency agent
can roll at the strike. People see with about a 0.2 s delay, so pros roll 0.1-0.3 s early by anticipating.
`RL_DELAY=2`: the agent acts on what it saw 0.2 s ago (perception and body state both delayed).

- gen10 zero-shot with the delay (pose-error model on): boss 10 v1 **1/20 wins**, damage 0.28 (without the delay: 20/30).
  It relied on reacting instantly.
- gen11 = gen10 + 3M steps with the delay: training wins plateau around 20/60. Held out: v1 0.61 / 2 of 30, v3 0.58 / 8,
  boss 9 0.11 / 0, x1.4 faster 0.13 / 0. Style: dodged 0.76 of near swings (gen10: 0.4), hit 0.13. Its rolls now land
  at the true strike while it sees 0.2 s late, so it anticipates. The cost is offence: punishes need timing it no
  longer has.
- H35b (running, gen12): an internal forward model (Miall & Wolpert 1996, the cerebellum as a Smith predictor). A head
  predicts the current percept from the delayed stack, trained by supervision because the true percept arrives 0.2 s
  later. The policy acts on the delayed stack plus that prediction (`RL_FWD=1`).

H35b result (gen12 = gen11 + forward-model head, 3M steps, 0.2 s delay, pose-error model). The prediction loss fell
from 0.16 to 0.09. Held out, 30 fights each: v1 0.64 / **5** wins (gen11: 0.61 / 2), v2 0.73 / 2, v3 0.69 / 9 (0.58 / 8),
boss 9 0.11 / 0 (0.11 / 0). Style unchanged: dodged 0.77-0.81, hit 0.12-0.13, roll lead +0.02 to +0.04 s. A small,
within-noise gain. An explicit forward model doesn't recover what the delay costs, likely because the 4-frame delayed
stack already lets the policy extrapolate implicitly.

Where this leaves the delay question: with human latency, the agent anticipates well (it dodges 4 of 5 near swings),
but it wins 2-9 of 30 instead of 20. The gap is in offence, since punishing needs a current view of the boss's
recovery. People close that gap with the boss's rhythm (they know when a string ends), which points to memory of the
string (a recurrent policy) rather than a better one-step predictor. Next step on this line: a GRU policy with the delay.

## H36: sample efficiency, measured in fights (Aryan, Dec 2: "20k fights is way too much - fix the learning method, strategy and architecture")

Audit: the PPO generalist line used about 52,000 fights in total (gen1 3.7k, gen2 19.5k, then 3-5k per generation).
PPO is on-policy: each fight feeds a few gradient steps and is then thrown away. Fights to first win, from scratch:

| learner | boss 6 | boss 8 | boss 9 | boss 10 (real hitboxes) |
|---|---|---|---|---|
| model-based planner (Bayesian boss model + imagination) | **6, 6, 7** | 9-12 | 12-31 | none in 40-63 (x 3 seeds, 10 variants) |
| PPO generalist | | | (gen1 thousands) | ~1k+ fights even from a 20k-fight prior |
| replay + high-UTD DQN on 0.1 s buttons (`scripts/rl_efficient.py`) | | | | none in 300 |
| same with 0.3 s motor chunks (`--options`) | **80** (17/20 wins by 200) | | | none in 180 (2 seeds) |
| chunks, curriculum boss 6 -> 10 | | | | none in 100 (2 seeds), damage decays |

1. The planner is already human-scale on the bosses whose rules its world model can represent (6-31 fights).
   What fails on boss 10 is the model, not the amount of data.
2. Keeping and replaying every fight, plus committing to 0.3 s motor chunks, takes the model-free learner from
   thousands of fights to 80 on boss 6. Boss 10 stays out of reach for it: getting hit before learning to roll
   through swings is a credit-assignment wall, which is also where gen4/5 collapsed into fleeing.
3. H36c (running): innate reflexes as options. Newborns respond defensively to looming objects before any learning
   (Ball & Tronick 1971), and a first-time player brings that to their first boss. `loom_wait` / `loom_guard` hold
   still (or guard) and roll sideways the moment any blade point's time to contact drops under 0.3 s; `close_strike`
   walks in and swings. Sanity check on boss 10, reflex alone with no learning: 6 fights survived 303-1572 steps, with
   2-18 dodges each (walk-in-and-stand: 141-318 steps, 0 dodges). The learner only chooses when to use them.

H36c-e results, all from scratch, fights to first win (one seed each unless stated):
- Reflex options on boss 10 (2 seeds): no win in 160-180 fights, damage about 0.06. The reflex keeps it alive (a reflex-only
  policy survives 2-7x longer) but doesn't give it offence.
- Bootstrapped ensemble for exploration (5 heads, a head per fight, 70% masks; Osband et al. 2016) on boss 6:
  **first win at fight 55** (single head: 80), 15/20 wins by fight 160.
- Same with truncated Monte-Carlo targets over 1.5 s (the planner's objective, but learned): first win at 86, 7/20 by 160.
- PPO adapting to the unseen boss 9 with 16 passes per batch and small batches (3 seeds): 1 first win (fight 16), then
  collapse. Worse than the default (5 / 10 / 35).

Conclusion so far: the fast learner is the model-based planner (6-31 fights), and its speed comes from structure: a
boss model keyed by move and clock, imagination over 1.5 s, and Bayesian counts that need few examples. Model-free
learners, even with replay, ensembles, motor chunks and reflexes, need 55-80 fights on the easiest boss and fail on
boss 10. The planner fails on boss 10 because its model is missing pieces, not data:
- Traced over 4 fights: 9 of 16 swings at 1.6 m hit it. 7 hits were the stomp shockwave, an expanding ring its
  hit table (move, clock, distance, bearing) cannot represent well.
- Half the hits landed on roll frames 15-24, after its i-frames (2-14) ended. Its rolls are timed to the strike, but
  boss 10's long active windows keep hitting after that.
Next: give the planner's imagination the ring hazard and active-window length, so the 6-fight learner covers boss 10.

## H37: the planner's hit tables ignored dodged and blocked contacts (a learning bug), and fixing it made boss 10 worse

`learned_planner.observe` learned P(hit) only on frames where I could be hurt. A swing I rolled through or blocked
added no evidence that it reached me, and the frames after it counted as misses. The a2b10c tables gave p(hit) at
1.6 m of 0.03-0.05 for slice and spin, swings that hit a standing player every time (H24 probe). Fix (`LP_CONTACT=1`):
a dodged or blocked contact counts as a hit of the geometry. From scratch on boss 10, 43 fights each:

| | damage by blocks of 10 fights | wins |
|---|---|---|
| contact fix, seed 1 / 2 / 3 | 0.00 0.04 0.05 0.09 / all 0.00 / 0.01 0.06 0.05 0.06 | 0 |
| no fix, seed 1 | 0.02 0.17 0.29 0.22 | 0 |

With correct beliefs about boss 10, the planner sees close range as too dangerous and stops engaging. Its decision
rule (damage dealt minus risk x damage taken over a 1.5 s imagination) finds no positive plan there, because the
winning pattern (roll through the swing, then punish the recovery) pays off beyond its horizon and depends on
i-frame timing it can't imagine precisely. The wrong beliefs were what let it engage at all. So the planner's sample
efficiency comes with a ceiling: it covers bosses whose rewards are reachable within its imagination, and boss 10
isn't one of them. `LP_CONTACT` stays off by default; the fix is correct but exposes the decision-rule limit.

H35c (gen13 = gen12 + long-lag frames for string memory, `RL_LONG`, 0.2 s delay): held out, 30 fights each: v1 0.62 / 6
wins, v2 0.62 / 1, v3 0.50 / 2, boss 9 0.18 / 0. No better than gen12. Stacked past frames don't give it the boss's
rhythm either; the remaining step on this line is a recurrent policy, folded into H38 below.

## H38: learning a new boss from memory, without gradient steps (RL², Duan et al. 2016; Wang et al. 2018)

Every learner above adapts to a new boss by changing its weights, which is slow and noisy (H32: 5 / 10 / 35 deaths to
first win on boss 9, even from a strong prior). People don't retrain between attempts. They remember what killed them
("the stomp comes after the second slice") and play the next attempt differently. RL² trains that directly:
- A GRU policy (`scripts/rl_meta.py`) also sees its previous action, previous reward and whether the fight just ended.
- Its memory carries across the fights of one trial: 5 fights against the same randomly drawn boss variant
  (`RL_TRIAL=5`, x0.6-1.5 swing speeds). It is reset only when a new variant starts.
- Trained with PPO (backprop through time) over thousands of variants of bosses 10, 6 and 8, starting from gen9's
  weights. The outer loop is slow, but what it learns is a fast inner loop: how to use the first fights' outcomes to
  play better in later ones.
- Test, with no weight updates at all: held-out boss 9 and boss 10 variants (void: those ids were the base boss). Measure wins and damage by fight
  index 1-5 within a trial. Success means fight 5 beats fight 1, and fights to first win on boss 9 go below the 5-35 of
  online PPO.
Smoke test: init from gen9 keeps its skill (22/25 wins on boss 10 wide variants in the first 20k steps). Training
started: 3M steps, 6 envs, ~550 steps/s.

H38 result (meta1: RL² from gen9, 3M steps = 6.6k fights, trials of 5 fights on wide boss 10/6/8 variants; ends at 56/60
training wins). Held out, 10 trials x 5 fights, memory kept across a trial vs wiped before every fight:

| test | memory kept: wins by fight 1-5 (of 10) | memory wiped | 
|---|---|---|
| boss 9 v1 (never trained on) | 8 6 6 3 4 = 27/50, damage 0.84 -> 0.71 | 6 4 1 5 7 = 23/50 |
| boss 10, all swings x1.7 faster | 0 in 50, damage 0.08-0.13 | 0 in 50 |

1. Generalization improved: on boss 9 it wins about half its fights zero-shot (gen9: 7/30), from training on more
   variants with memory. That counts as zero fights to first win on boss 9 (online PPO from gen8 needed 5-35).
2. No in-trial adaptation: fight 5 is no better than fight 1, and wiping memory costs about nothing. Diagnosis: with
   instant perception every boss variant can be handled by reacting to what's visible, and the training trials were
   95% wins, so nothing pushed the memory to carry information between fights.

H38b (running, meta2): make memory necessary in the way a real souls boss does.
- Rhythm variants (`ARENA_RHYTHM=1`, variant >= 400000): every move gets a fixed, per-variant hold before its strike
  (0, 0.27, 0.53 or 0.8 s), the same every time, like Elden Ring's delayed attacks. Unknown in fight 1, learnable.
- Human 0.2 s perceptual delay (`RL_DELAY=2`). Reacting to the release is then too late, so the agent must predict the
  delay from experience. This is what people learn across attempts at a boss.
- Init from gen11 (trained with the delay); 4M steps. Smoke test: 0/22 wins, damage 0.37, so there's room to adapt.

H38b result (meta2: RL² from gen11, 3.8M steps = 6.8k fights, 0.2 s delay, rhythm variants; training log 51/60 wins,
almost all of them on bosses 6 and 8). Frozen weights, tested through the training workers on "unseen variants" (void: the base boss)
(`--evalw`, worker seeds 900+, knight), 8 trials x 5 fights per boss. Wins by fight index:

| boss | memory kept | memory wiped |
|---|---|---|
| 10 | 1 0 0 0 1 (damage 0.59-0.71) | 1 0 0 1 0 (0.42-0.70) |
| 9 | 1 2 4 0 2 | 1 2 6 1 1 |
| 6, 8 | 8/8 every fight | 8/8 every fight |

No adaptation across fights, and memory makes no difference. The rhythm holds also don't hurt: boss 10 with holds and
the delay (0.62 damage, ~5% wins) matches gen11 on boss 10 without holds (0.61, 2/30). So there was nothing for memory
to learn. What limits boss 10 under a human delay is motor skill (rolling through long active windows, then
punishing), not missing knowledge about this boss's timing. The eval through `evaluate()` (own reward signal and
arena path) agreed: boss 10 v700500 1-2/10 per fight index, boss 9 0-4/10, flat.

What H36-H38 add up to, in fights:
- Learning a new boss on top of prior skill already takes 0 fights when it falls inside the trained family: meta1 wins
  27/50 first attempts on unseen boss 9, and all bosses 6/8 variants. Online PPO needed 5-35 deaths.
- Fights a boss needs beyond that are motor-skill practice, which neither memory (RL²) nor replay shortens on boss 10.
- The cost that's still far from human is the one-time prior: about 50k fights for the gen line, plus 6.6k for meta1.
  People build that prior from other games and from watching others play. The next lever is learning from watching:
  imitation from demonstrations (the planner, which learns bosses 6/8/9 in 6-31 fights, or recorded play) to cut the
  prior, instead of trial and error.

## H39: learning from watching cuts boss 10 from "never" to about 10 fights (Dec 3)

People build their prior partly by watching others play (observational learning, Bandura 1977; for agents,
behaviour cloning and VPT, Baker et al. 2022). `scripts/rl_imitate.py`: a student network with no prior watches K
fights of an expert on boss 10 (gen9, standing in for recorded play), copies its actions by supervised learning (no
reward), and is tested on 20 fresh boss 10 fights (variant ids that were silently the base boss) with no practice. Then it practises with PPO
(`rl_generalist.py --init`, 2 envs, per-fight log).

| watched fights | student wins of 20 with no practice (seed 1 / seed 2) | damage |
|---|---|---|
| 5 | 0 / 1 | 0.37 / 0.56 |
| 20 | 6 / **15** | 0.73 / 0.95 |
| 50 | 13 / - | 0.87 |

Practice after watching (seed 1), wins per block of 20 fights:
- watched 5: **first win at practice fight 6** (11 fights in all); 2 1 0 3 2 1 6 4 7 6.
- watched 20: first win at practice fight 8 (it already wins 6/20 cold); 4 3 3 2 9 10 8 11 10, so about half by
  practice fight 100.
- same PPO from scratch: **0 wins in 428 fights** (and replay DQN: 0 in 300, H36).

Copy accuracy is only about 50% (the expert samples its actions, so half of its choices are near-ties), yet the copy
plays nearly as well. Boss 9 with 5 watched fights gives 0/20, because the expert itself wins 0/5 there: watching only
helps when the watched player is good.

This is the first method that gets boss 10, which no from-scratch learner had beaten, into a human number of attempts:
5-20 watched fights plus 6-8 tries. Caveats: the expert's own actions are used. Learning from real footage needs an
inverse-dynamics step that reads the actions off the video (VPT); the pose net (H34) already reads the boss, and the
same approach can label the player. And the expert here was itself expensive to train. For a person that cost is
someone else's skill, which is how a YouTube guide works.

## H40: watching without the expert's actions (Aryan's watch notes, Dec 3, item 1), in progress

`scripts/rl_idm.py`. The student first learns an inverse dynamics model (IDM) from its own fights: the frames around
a step (boss features plus the player's own displacement and facing, t-1 .. t+2) map to the action taken. Then it labels
the watched fights with it and clones the labels. BCO(alpha) rounds play the clone and add those fights to the IDM
data. Watched bosses are variants 305000+ and the 20 test bosses are 300100-300119. Neither is reachable by the training
variant hash (100-100099, +200000 wide), so the test bosses were never seen in training and never watched.

IDM accuracy on 10 held-out expert fights (offline pilot):

| IDM trained on | exact action | button | direction |
|---|---|---|---|
| 10 own random fights (motor babbling) | 0.12 | 0.41 | 0.23 |
| 40 own random fights | 0.26 | 0.53 | 0.36 |
| ceiling: 20 expert fights with true labels | 0.63 | 0.80 | 0.69 |

Two changes were needed to get there. Player-motion features took accuracy from 0.07 to 0.18: the policy's features
describe the boss, not the player. A factorised direction x button head took it to 0.26.

H40 pilot, cloning K=20 watched fights (seed 1), wins of 20 on the test fights (base boss, see erratum; gen9 itself wins 19/20 there):

| labels | cold wins | damage |
|---|---|---|
| expert's true actions (H39 setup) | 12 | 0.82 |
| IDM event-labelled, 10-30 own fights (+ 10 min with a practice dummy, BCO rounds) | 0 | 0.08-0.16 |
| true actions, but only steps where the player can act | 0 | 0.62 |
| true buttons replaced by the visible event + true directions | 7 | 0.70 |
| visible event + IDM direction | 2-3 | 0.57-0.66 |

Why event-labelled labels failed: on about half the steps the player is locked in a swing, roll or stagger. There the
expert presses guard (43%) or roll (18%), which only fill the 0.33 s input buffer, and a roll queued in a swing fires
when the swing ends. No video shows that press, so an IDM can't read it (4% accuracy on locked steps vs 49% on free
ones), and garbage labels there wreck the clone. Fix: label buttons by the visible event instead ("a roll starts on
this step", "guarding"). Pressing at that step still starts it, through the buffer. A person watching a guide does the
same: "roll right after the third swing", not the frame of the press. Added a practice dummy (variant 9999: the boss
never attacks) so the student can learn its own controls without a boss fight; it is reported in minutes, not fights.

H40 main result: 5 seeds per arm, cold wins on the same 20 test fights (base boss, see erratum), 95% bootstrap CI over seeds and bosses.
The event-labelled arm also uses 20 own fights (10 random + 2 BCO rounds of 5) and 10 minutes with the practice dummy.

| watched | expert's true actions | visible event + true direction | event-labelled (no actions) |
|---|---|---|---|
| 5 | 0.12 [0.03, 0.24], damage 0.62 | 0.05 [0.00, 0.14], 0.42 | 0.01 [0.00, 0.06], 0.37 |
| 20 | **0.49** [0.34, 0.64], 0.81 | 0.36 [0.20, 0.53], 0.72 | **0.44** [0.26, 0.63], 0.74 |

With 20 watched fights, labels read from the video lose almost nothing against the true buttons (0.44 vs 0.49, CIs
overlap heavily). The direction reader gets 0.71-0.79 of free-step directions right. With 5 watched fights the
event-labelled clone rarely wins cold (1 of 100). Practice from those clones is running next.

Practice after watching with event-labelled labels (PPO, 2 envs, boss 10 wide variants), fights to first win over 5 seeds:
- watched 5: 5, 5, 35, 46, 56 (median 35).
- watched 20: 1, 4, 4, 4, 23 (median **4**); win rate per 20 practice fights mostly 2-8.
Total own fights for the K=20 arm: 20 for learning the controls and the reader (10 random + 10 BCO) + a median of 4
practice fights, plus 20 watched fights and 10 minutes with the dummy. From scratch the same PPO had 0 wins in 428.
PPO practice doesn't raise the win rate above the cold clone's (on-policy updates from 2 envs are noisy). That's
the job of the DQfD-style rival (demos kept in replay), still to do.

H40 under human conditions (item 2 of the notes): the teacher is gen11 (trained with the 0.2 s delay and the pose-net
error model); the student and the test use the same delay and noise. gen11 itself wins 8/20 on the test bosses.

| labels (K=20, seeds 1 / 2 / 3) | cold wins of 20 | damage |
|---|---|---|
| true actions, student fully delayed | 3 / 2 / 4 | 0.53-0.62 |
| visible event + true direction, fully delayed | 0 / 0 / 0 | 0.21-0.29 |
| read off, fully delayed | 0 / 0 / 0 | 0.21-0.26 |
| ablation: true actions with presses made while locked set to none | 0 | 0.18 |
| ablation: true, locked steps keep only roll + guard presses | 0 / 0 | 0.44-0.47 |
| true actions + efference copy (own body state current, boss view delayed) | 5 / 4 | 0.67-0.68 |
| visible event + true direction + efference copy | 1 / 4 | 0.60-0.62 |

What went wrong: when the student sees its own body 0.2 s late as well, it can't tell when its own swing or roll
ends. Locked and free moments look alike to it. Then labels that say "do nothing while locked" teach passivity in
states that look free, and the event-labelled clone stops engaging (damage 0.2). Re-timing the labels into the input buffer
didn't fix it. What fixed it is how people work: the visual delay applies to the boss, but your own body is known now,
from the motor command (efference copy; Wolpert, Ghahramani & Jordan 1995). With that, both true and event labels work
again under the delay (`rl_idm.py --own 1`, default when RL_DELAY > 0). One limit: the pose-net noise is applied to the
boss keypoints but not to the player's own motion, which a video IDM would also have to read.

Event-labelled labels under human conditions, with the efference copy (K=20, seeds 1 / 2 / 3, cold wins of 20):
true actions 5 / 4 / 2 (18%), visible event + true direction 1 / 4 / 0 (8%), **event-labelled 5 / 2 / 1 (13%)**,
damage 0.51-0.64; the direction reader gets 0.74-0.83 of free-step directions right. The teacher itself (gen11) wins
8/20 (40%). Watching without actions still works under a human delay and pose noise, at a lower level that follows the
weaker delayed teacher.

H40b, the DQfD-style rival (item 2): `rl_efficient.py --demos`. The watched fights, labelled by the event-labelled reader,
with rewards event-labelled (boss and player health, outcome), stay in their own replay. They get n-step TD and a
large-margin loss (the watched action must beat the others by 0.8; Hester et al. 2018), 5,000 updates on them alone
before the first own fight, then 25% of every batch. Same 3 seeds and watched fights as the BC arm (cold clones there:
8 / 13 / 5 wins of 20). Practice on boss 10 wide variants, 2 envs:

| | fights to first win (seeds 1 / 2 / 3) | wins per 20 practice fights |
|---|---|---|
| DQfD (demos in replay) | **2 / 6 / 3** | 6 2 1 1 0 / 5 1 0 1 2 / 4 5 2 3 4 |
| BC clone + PPO practice | 23 / 4 / 1 | 0 3 4 5 6 6 8 / 7 5 7 4 4 7 8 / 5 4 6 4 8 2 |

Both reach a first win within a handful of own fights. Neither gets better with practice: DQfD drifts down as its own
transitions outnumber the demos, and PPO hovers at the clone's level. Fast first wins are solved; improving through
practice is the open problem now.

Learning from deaths as well as wins (item 2), human conditions, true labels, K=20, seeds 1 / 2 / 3, cold wins of 20:
plain cloning 5 / 4 / 2; dropping the last 2 s before each watched death 5 / 3 / 5; pushing those actions away
(unlikelihood loss) 4 / 5 / 3. Within noise. The last 2 s of lost fights are only 1% of watched steps, so outcome
weighting this narrow changes little. A wider credit window, or inferring which earlier choice caused the death, is
the version worth trying (planner-side, item 5).

## ERRATUM (Dec 3): every boss variant numbered 9000 or above was the base boss

`apply_variant` in godot_arena2/main.gd handled the special tests 9001-9005 in a branch `if v >= 9000: ... return`.
That branch caught every larger variant too, which returned with no change, so each variant >= 9000 was the plain
base boss. Found because rhythm variants and normal ones gave identical results, fight for fight (H38b recheck).
Fixed (`9000 <= v < 10000`), and checked: standing still on one seed, the first hits land at steps 28/31/47 on the base
boss, 57/78/97 on variant 300100, and 57/83/125 on 300101.

What this changes:
- Training "variant mixes" (ARENA_VARMIX: variants 100-100099) were about 91% base boss, and every "wide" variant
  (ARENA_WIDE, 200000+) was the base boss. So gen7-gen13, meta1/meta2 (H38) and the H39/H40 teachers trained on far
  less boss variety than stated.
- Held-out tests on variants 1-99 (v1, v2, v3: H28, H31c and later), the 9001-9005 speed tests and boss 9 v1 were real
  and stand.
- H38/H38b (RL²): its trials were never on different bosses, and the rhythm holds never existed. Those results are
  void, not negative. They need rerunning.
- H39/H40: the 20 "unseen test variants" (300100+) and the watched variants (305000+) were all the base boss 10, which
  the teacher had trained on. What H39/H40 show is learning boss 10 from watching it, which is still the fewer-fights
  claim. They don't show generalisation to new variants. Rerun on real variants started (H40v2).
- The x1.7 / x0.5 results (9004, 9005) were real.

H40v2, rerun on real boss 10 variants (after the fix). Teacher gen9; it trained on what was almost only the base boss.
K=20 watched, 5 seeds, 20 test variants (300100-300119, now real):
- gen9 itself wins 7/20 on the test variants, and 1-8 of its 20 watched fights.
- Student with the expert's true actions: 6 / 4 / 2 / 2 / 5, rate **0.19** [0.07, 0.34], damage 0.60.
- Student with event-labelled labels: 1 / 1 / 0 / 0 / 1, rate **0.03** [0.00, 0.09], damage 0.44.
Across real variants, a clone of a 35% teacher keeps about half the teacher's rate with true labels, and the
event-labelled clone drops much further. Watching an expert who mostly loses gives fewer clean examples for the reader and
the clone. The H40 numbers (44% vs 49%) were for boss 10 itself, watched and tested. Next: retrain the teacher on real
variants (genW), then repeat.

H40v2 on normal-range variants (x0.8-1.25 speeds, variants 100100+, never seen in training since every variant >= 9000
used to be the base boss). K=20, 3 seeds: gen9 itself wins 8/20 of the test variants and 5-9 of its 20 watched
fights. Students: true actions 2 / 3 / 4 (15%), event-labelled 2 / 2 / 2 (10%). On wide variants (x0.6-1.5), genW (gen9 + 3M
steps on real wide variants, ending around 13-22% training wins) also wins 8/20; its true-label clone gets 3/20.

The bigger finding: the prior isn't robust. gen9 wins about 95% on the base boss 10 but 35-40% once the moveset
really changes, the failure Aryan set as the bar on Dec 1. Watching can only pass on what the teacher has. So the
priority is a generalist trained on real variants (genN: gen9 + 3M steps on real normal-range variants, running), and
then the watching and RL² experiments on top of it.

## H41: what breaks the generalist on real variants (Dec 3)

`ARENA_VARMASK` applies only some kinds of change, with the same random draws, so a variant keeps its other values
(s speed, l lunge, d damage, h delayed swings, t strings). genN (gen9 + 3M PPO steps on real normal-range variants),
20 held-out variants x 3 fights per mask, Wilson 95% CI:

| change applied | wins | damage |
|---|---|---|
| none (base boss, 60 fights) | 41/60 = 0.68 [0.56, 0.79] | 0.85 |
| lunge only | 39/60 = 0.65 [0.52, 0.76] | 0.85 |
| strings only | 37/60 = 0.62 [0.49, 0.73] | 0.82 |
| delayed swings only | 34/60 = 0.57 [0.44, 0.68] | 0.82 |
| damage only | 31/60 = 0.52 [0.39, 0.64] | 0.81 |
| **swing speed only** | **25/60 = 0.42** [0.30, 0.54] | 0.78 |
| all together (H40v2 test, 6 fights per variant) | 43/120 = 0.36 [0.28, 0.45] | 0.72 |

Speed is the biggest single factor, and the changes compound. Over 39 speed-only variants (3 fights each), wins fall
with the moves' mean speed (r = -0.29): 0.56 for variants with mean speed 0.97-1.03, 0.31 for variants faster than 1.03.
Damage-only (the boss hits 0.8-1.2x as hard) costs more than expected; with 60 fights it overlaps the others' CIs.
No scripted oracle gives a ceiling for boss 10 (Outside review item 1), so the per-variant ceiling is the best learned
agent: genN's per-variant win rate over 6 fights ranges 0/6 to 6/6, and 17 of 20 variants are beaten at least once.
Each obs now also carries the variant's mean and max speed ratio (`var_spd`, `var_spdmax`) for this kind of analysis.

H41b, forgetting check: gen9 through the same masks, variants and seeds (no perception noise, as for genN):

| change applied | gen9 wins of 60 | genN wins of 60 | gen9 - genN, paired per variant, bootstrap 95% CI |
|---|---|---|---|
| none (base boss) | 52 (0.87) | 41 (0.68) | |
| lunge | 54 | 39 | +0.25 [0.10, 0.40] |
| damage | 53 | 31 | +0.37 [0.23, 0.52] |
| strings | 47 | 37 | +0.17 [0.03, 0.32] |
| delayed swings | 43 | 34 | +0.15 [-0.07, 0.35] |
| swing speed | 39 (0.65) | 25 | +0.23 [0.05, 0.40] |
| all together | 26 (0.43) | (36% on 120) | |

The reviewer was right: genN is worse than gen9 on every kind of change, including the base boss. 3M PPO steps on
real variants made it forget and gained nothing. gen9 stays the prior. Its real weak spots are swing speed (0.65) and
delayed swings (0.72), and the changes compound (0.43 all together). Next steps for robustness, in that order: keep
gen9 as an anchor (KL / kickstarting) in any further training, and an RMA-style tempo reader (privileged per-move speed
in training, distilled into a reader of the first swings).

## H42: the recurrent-policy run fixes most of the variant brittleness, and memory isn't why (Dec 4)

meta3: the H38 RL² setup (`rl_meta.py`, GRU policy with previous action / reward / done inputs, PPO with full-rollout
updates, trials of 5 fights per variant) started from genN and trained 4M steps (1.5M + 2.5M after a container
restart) on real normal-range boss 10 variants with pose noise 0.15. Training wins went from ~15% to ~60% per 60 fights.
genN, trained 3M steps on the same variants with the feed-forward PPO, stayed at ~30%.

Frozen tests on fresh variants through the training workers (pose noise on, 36 trials x 5 fights, same variants for
every arm):

| memory | wins by fight 1-5 (of 36) | total |
|---|---|---|
| kept across a trial's fights | 24 29 26 31 25 | 135/180 = 0.75 |
| wiped between fights | 28 23 27 25 26 | 129/180 = 0.72 |
| none at all (reset every step) | 31 26 27 25 28 | 137/180 = 0.76 |

Memory contributes nothing, within a fight or across fights. The GRU learned to act as a feed-forward policy.

Same test variants and masks as H41 (no noise, 3 fights per variant):

| change applied | meta3 | gen9 | genN |
|---|---|---|---|
| none (base boss) | 15/15 | 52/60 (0.87) | 41/60 (0.68) |
| swing speed | **48/60 (0.80)** | 39/60 (0.65) | 25/60 (0.42) |
| delayed swings | **58/60 (0.97)** | 43/60 (0.72) | 34/60 (0.57) |
| all together | **42/57 (0.74)** | 26/60 (0.43) | 43/120 (0.36) |

So the policy is now robust to minor moveset changes (74% vs 43% for gen9, with no loss on the base boss). Since memory
plays no part, the gain must come from how it was trained. Candidates: PPO with one full-batch gradient step per epoch
over a 256-step x 6-env rollout (genN takes minibatch steps), a lower learning rate (2e-4 vs 3e-4), and the previous
action and reward as inputs (an efference copy of its own last command). An ablation (feed-forward net, same update
regime) will separate them. meta3 is the new prior and teacher.

H42b, what made meta3 robust: two ablations trained exactly like meta3 from genN (2.5M steps, 3 envs, 1 seed each),
tested on the same 20 variants x 3 fights (all changes, no noise):
- feed-forward (hidden state reset every step), with previous action / reward inputs: 31/60 (0.52);
- **feed-forward, no previous action / reward inputs: 45/60 (0.75)**, equal to meta3 (42/57 = 0.74).
Neither recurrence nor the extra inputs are needed; the extra inputs may even hurt (1 seed). The difference is the
update regime. genN's PPO takes 24 minibatch gradient steps per rollout (4 epochs x 6 minibatches of 512, lr 3e-4).
rl_meta takes 3 full-batch steps (3 epochs x 1, lr 2e-4), so each rollout moves the policy about 10x less. With
updates that small, training on real variants adds robustness without forgetting the base boss. The fast regime
overfits each rollout and forgets: genN dropped on the base boss as well. abl_ffnoprev, a plain feed-forward policy,
is the new prior and the teacher for the watching experiments.

## H40w: watching with the robust teacher (abl_ffnoprev) on real normal variants (Dec 4)

Same protocol as H40v2 (K=20 watched fights per seed, 20 test fights on held-out real variants, 5 seeds, RL_TAU=1), but the teacher is `abl_ffnoprev.pt` (H42b regime) instead of gen9.

| arm | wins / 100 | rate [95% boot CI] | dmg dealt | teacher wins while watched |
|---|---|---|---|---|
| true labels | 7,4,6,11,4 = 32 | 0.32 [0.16, 0.51] | 0.68 | 65/100 |
| event-labelled (effect_idm) | 3,6,5,11,5 = 30 | 0.30 [0.14, 0.50] | 0.66 | 65/100 |
| teacher on test set | 12/20 | 0.60 | | |

Direction reader accuracy 0.76-0.80.

**Reading.** With a stronger, robust teacher, the watch-only student doubles (H40v2: true 15%, event 10% → 32% / 30%), and the gap between true and event labels shrinks to 2 points, inside noise. Most of H40v2's shortfall was "weak teacher", not "bad labels". The remaining gap is teacher → student (0.60 → 0.31): 20 watched fights isn't enough to clone a policy, which motivates the practice phase and the K sweep.

## H43: headline test, watch the boss you will fight (Dec 4)

10 held-out real normal variants (100201-100210, outside both the teacher's training hashes and the earlier test set). For each: arm **same** watches 20 teacher fights of that boss; arm **other** watches 20 fights of other variants (the H40w protocol). Both then fight that boss 20 times. Event labels (effect_idm), teacher abl_ffnoprev, paired by variant.

| variant | same | other | teacher on it | teacher wins while watched (same) |
|---|---|---|---|---|
| 100201 | 6 | 5 | 17 | 16 |
| 100202 | 4 | 5 | 14 | 15 |
| 100203 | 2 | 2 | 10 | 10 |
| 100204 | 1 | 2 | 9 | 6 |
| 100205 | 10 | 2 | 12 | 15 |
| 100206 | 12 | 6 | 18 | 18 |
| 100207 | 3 | 11 | 16 | 17 |
| 100208 | 2 | 1 | 13 | 11 |
| 100209 | 3 | 7 | 13 | 14 |
| 100210 | 4 | 3 | 18 | 16 |
| total /200 | **47** | **44** | 140 | |

Paired difference +0.3 wins per 20 fights, bootstrap 95% CI [-2.4, +2.9]; sign test 5-4, p = 1.0. **Null.** Watching this exact boss does no better than watching others. Student wins track how hard the boss is for the teacher (r ≈ 0.48 for both arms), not what was watched.

**Reading.** The watch-only student is a reactive feed-forward clone. It already sees the boss's current move, so 20 fights of a specific boss add no information that its features lack; the bottleneck is clone quality (teacher 70% → student 23%), not variant knowledge. Getting variant-specific benefit from watching needs either a policy that conditions on what was watched (a context / tempo encoder fed the watched fights) or a practice phase that turns the clone into a competent fighter quickly. Both are next.

## H44: practice on a new boss, starting from the robust prior (Dec 4)

The three held-out bosses that the teacher found hardest in H43 (100203, 100204, 100205). Starting from `abl_ffnoprev.pt`, run PPO on that one boss (RL_FIXVAR, knight only, 4 envs, slow regime: 3 full-batch epochs, lr 2e-4) for 150k steps, about 180 fights. The control is the same setup at lr 1e-12, which is effectively frozen. Wins per 20 fights, in finishing order:

| boss | arm | fights 1-20 | 21-40 | 41-60 | 61-80 | 81-100 | 101-120 | 121-140 | 141-160 |
|---|---|---|---|---|---|---|---|---|---|
| 100203 | practice | 12 | 15 | 15 | 11 | 11 | 13 | 14 | 15 |
| 100203 | frozen | 11 | 14 | 12 | 12 | 6 | 7 | 8 | 9 |
| 100204 | practice | 13 | 15 | 15 | 20 | 17 | 17 | 16 | 18 |
| 100204 | frozen | 11 | 10 | 14 | 9 | 11 | 10 | 9 | 12 |
| 100205 | practice | 13 | 18 | 18 | 18 | 18 | 17 | 18 | 19 |
| 100205 | frozen | 14 | 12 | 13 | 14 | 11 | 11 | 7 | 10 |

Totals over the full runs: practice 425/540 (79%), frozen 279/514 (54%).

**Reading.** From the robust prior, a new boss goes from about 55% to 85-90% within 20-40 fights on two of the three bosses. The third (100203) holds around 65-70% while the frozen copy drifts down. That is the sample-efficiency regime we want: tens of fights, not 20k. For comparison, scratch PPO won 0 of 428 fights on the base boss.

Caveat: the frozen arm drifts down on 100203 and 100205 (around 12/20 → 8/20), which a frozen policy shouldn't do. Possible causes are a non-stationarity in the worker (restarts or trial bookkeeping) or simply noise. I'm checking it with a proper frozen evaluation; until then, read the gain against the frozen arm's first 40 fights (about 56%), not its tail.

### H44b: all 10 held-out bosses

Same protocol on the other 7 held-out bosses (130k steps, about 130-180 fights each). Wins per 20 fights, P = practice (lr 2e-4), F = frozen (lr 1e-12); the last bin can be partial:

| boss | P 1-20 | 21-40 | 41-60 | 61-80 | 81-100 | 101-120 | 121-140 | F 1-20 | 21-40 | 41-60 | 61-80 | 81-100 | 101-120 | 121-140 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100201 | 17 | 16 | 16 | 16 | 16 | 15 | 17 | 12 | 13 | 13 | 13 | 16 | 16 | 11 |
| 100202 | 13 | 15 | 18 | 20 | 20 | 19 | 10* | 16 | 18 | 13 | 14 | 16 | 13 | 5* |
| 100203 | 12 | 15 | 15 | 11 | 11 | 13 | 14 | 11 | 14 | 12 | 12 | 6 | 7 | 8 |
| 100204 | 13 | 15 | 15 | 20 | 17 | 17 | 16 | 11 | 10 | 14 | 9 | 11 | 10 | 9 |
| 100205 | 13 | 18 | 18 | 18 | 18 | 17 | 18 | 14 | 12 | 13 | 14 | 11 | 11 | 7 |
| 100206 | 16 | 19 | 19 | 19 | 17 | 19 | 19 | 18 | 14 | 18 | 20 | 16 | 15 | 16 |
| 100207 | 12 | 15 | 19 | 20 | 16 | 16 | 16 | 16 | 13 | 16 | 14 | 15 | 19 | 18 |
| 100208 | 16 | 18 | 14 | 18 | 16 | 20 | 19 | 10 | 16 | 14 | 14 | 12 | 14 | 12 |
| 100209 | 16 | 14 | 17 | 17 | 18 | 14 | 16 | 16 | 16 | 17 | 12 | 13 | 18 | 14 |
| 100210 | 15 | 17 | 16 | 19 | 16 | 18 | 11* | 9 | 16 | 15 | 16 | 14 | 13 | 11* |

\* partial bin.

Mean win rates:

| measure | win rate |
|---|---|
| practice, fights 1-20 | 0.71 |
| practice, fights 41-140 | **0.85** |
| frozen, fights 1-140 | 0.68 |
| frozen, fights 1-40 | 0.69 |

Paired by boss, practice (fights 41-140) minus frozen (fights 1-140) is **+0.17 [0.12, 0.23]**, positive on 10 of 10 bosses (sign test p = 0.002).

**Conclusion.** A robust prior plus about 40 fights of slow-regime practice adapts to a new boss: 0.69 → 0.85. Most of the gain arrives by fight 40, and the frozen drift seen in H44 doesn't recur on most of the new bosses.

### H44c: retention after practice

Each practised checkpoint, plus the prior, played 20 sampled-policy fights on the base boss and 20 on the standard test variants (TEST0..+19), with the same fight seeds for all (`scripts/eval_retention.py`).

| policy | base boss /20 | standard test set /20 |
|---|---|---|
| prior (abl_ffnoprev) | 19 | 15 |
| practised on 100201..100210, mean | 18.6 (16-20) | 14.2 (11-17) |

No meaningful forgetting. The slow regime adapts to the practised boss and keeps the others, which is the property genN's fast regime lacked (H42b).

## H45: does knowing the boss's true speed help? (RMA phase 1, Dec 4)

The oracle arm appends privileged tempo, log mean and log max move-speed ratio against the base boss, to the policy input (RL_ORACLE=1, new input columns start at zero weight). Control is the same continuation without it. Both start from abl_ffnoprev and run 1M steps under abl_ffnoprev's own training settings (RL_TRIAL=5, shaped reward, PNOISE 0.15), one seed each. Evaluation: 60 fights, one per variant, sampled policy.

| policy | normal variants (100100+) | speed-only (VARMASK=s) | wide (300100+) |
|---|---|---|---|
| prior abl_ffnoprev | 43 | 49 | |
| control (+1M steps) | 32 | 31 | 33 |
| oracle (+1M steps) | 50 | 51 | 38 |
| oracle, tempo input zeroed at test | 48 | 51 | |

**Reading.** On paper, oracle beats control by +0.30 [0.15, 0.45]. But zeroing the oracle's tempo input at test costs nothing (48 vs 50, 51 vs 51), so the policy doesn't use the information. The gap comes from the control run getting worse during continued training (43 → 32), not from the oracle helping. So the oracle-vs-inferred gap is about zero, which means a distilled tempo reader would have nothing to recover. Tempo, at least as a global speed scalar, isn't the bottleneck for this policy; the features (move state, TAU time-to-contact) already carry the timing it needs.

Side finding: a 1M-step continuation of a good policy can lose 10+ points in one seed even in the slow regime. Any "more training" claim needs several seeds plus a check against the starting checkpoint. This also argues for keeping the best checkpoint by held-out eval, rather than the last one.

Tempo reader step 2 is dropped. Per-move tempo (rather than the global scalar) remains untested.

### H44d: can practice go faster?

Four bosses (100201, 100203-100205), 80 fights each. Total wins per 20-fight bin, summed over the 4 bosses (max 80 per bin):

| setting | 1-20 | 21-40 | 41-60 | 61-80 |
|---|---|---|---|---|
| lr 2e-4, 3 epochs (H44) | 55 | 64 | 64 | 65 |
| lr 2e-4, 8 epochs | 51 | 56 | 55 | 63 |
| lr 6e-4, 3 epochs | 43 | 46 | 52 | 47 |
| frozen | 48 | 49 | 52 | 48 |

More aggressive updates don't speed adaptation. lr 6e-4 is *worse than frozen*, which matches the fast regime's forgetting (H42b). The slow regime is already the fastest of the three, adapting within about 20-40 fights. Doing better needs something other than a bigger step, such as reusing each fight's data off-policy, or a better prior.

## H46: watch then practise, starting from a 20-fight video clone (Dec 4)

Init = the H40w event-labelled students (effect_idm, K=20, seeds 1-4; about 30% on the test set), then the same practice as H44 on one boss, 150k steps (about 200 fights). Reference: from-scratch practice on 100204.

| boss | wins / fights | wins per 20 fights |
|---|---|---|
| 100201 | 23/209 | 8, 2, 0, 2, 0, 0, 1, 3, 4, 3, 0 |
| 100203 | 35/206 | 3, 5, 7, 1, 0, 0, 6, 1, 4, 6, 2 |
| 100204 | 7/207 | 1, 0, 0, 0, 0, 3, 0, 0, 2, 1, 0 |
| 100205 | 52/198 | 2, 3, 9, 6, 3, 7, 7, 4, 4, 7 |
| scratch, 100204 | 0/583 | all 0 (damage dealt 0.01-0.06) |

**Reading.** Watching 20 fights is worth a lot against scratch (14% vs 0%, with damage dealt 0.5-0.8 vs 0.05). But practice from the clone doesn't climb within 200 fights, and on 100201 it collapses from 8/20 to about 0. The robust prior climbs to 85% in 40 fights. One likely cause: the clone's value head was never trained (BC fits only the policy), so early PPO advantages are noise and the first updates damage the cloned policy. The standard fix is a critic warm-up, training only the value head for the first updates. Testing that next (H46b).

### H46b: critic warm-up doesn't rescue clone + practice

Same as H46, but for the first 15 updates (about 40 fights) only the value head trains, so the cloned policy is unchanged (`--vwarm 15`).

| boss | H46 wins | H46b (warm-up) wins |
|---|---|---|
| 100201 | 23/209 | 28/213 |
| 100203 | 35/206 | 40/223 |
| 100204 | 7/207 | 6/234 |
| 100205 | 52/198 | 38/262 |
| total | 117/820 (14%) | 112/932 (12%) |

No change. During warm-up the frozen clone wins 0-5 per 20 fights, so the clone really is about 10-15% on these hard bosses, and PPO can't climb from there in 200 fights. The untrained critic wasn't the problem.

**Takeaway (H44-H46).** In this arena, fights-to-learn a new boss is set by the prior. From the robust prior it takes about 40 fights, from a 20-fight clone more than 200, and from scratch it never gets there (0 of 583). Watching helps a beginner get started (0% → about 14%) but is no substitute for a broad prior. The practical recipe: a broad prior trained across varied bosses in the slow regime, then about 40 fights of slow practice per new boss.

## H47: broadening the prior over the wide speed range (Dec 4)

Continue abl_ffnoprev for 1M steps on wide variants (ARENA_WIDE=1, speeds ×0.6-1.5), with the slow regime and abl_ffnoprev's own reward and perception noise. Two seeds, snapshots every 20 minutes.

**Selection** (60 fights each on normal 100100+ and wide 300100+, 7 candidates):

| checkpoint | total /120 |
|---|---|
| prior | 88 |
| s1 at 0.49M | 83 |
| s1 at 0.83M | 99 |
| s1 final | 75 |
| s2 at 0.36M | 78 |
| s2 at 0.73M | 75 |
| s2 final | 79 |

**Confirmation** of the selected s1 at 0.83M, on fresh variants (100300+ and 300300+, 60 each):

| set | selected checkpoint | prior |
|---|---|---|
| normal | 46 | 41 |
| wide | 39 | 38 |
| pooled difference | +0.05 [-0.04, 0.14] | |

**Reading.** Broadening over wide speeds gives at most a small gain that isn't significant. Most snapshots are no better than the prior, and both final checkpoints are worse (75 and 79 of 120 vs 88), the same continued-training decay as H45. abl_ffnoprev stays the prior. The decay across seeds in H45 and H47 suggests the shaped training reward and the win-rate evaluation have come apart, so more of the same training is not the lever. Kept: `results/rl/h47/wide_s1_829440.pt` as an alternative prior.

## H48: reusing past practice fights (Dec 4)

Feed-forward PPO that also trains on the last R rollouts (`rl_meta.py --replay R`), same 4 bosses, 80 fights each. Wins per 20-fight bin, summed over the 4 bosses (max 80 per bin):

| setting | 1-20 | 21-40 | 41-60 | 61-80 | total /320 |
|---|---|---|---|---|---|
| no replay, slow regime (H44) | 55 | 64 | 64 | 65 | 248 |
| replay last 3 rollouts | 52 | 52 | 54 | 46 | 204 |
| replay last 7 rollouts | 47 | 42 | 61 | 48 | 198 |
| frozen | 48 | 49 | 52 | 48 | 197 |

Replay removes the gain entirely: both replay arms land on the frozen baseline. Stale on-policy data with old advantages hurts PPO here, the same pattern as the faster settings in H44d. Proper off-policy reuse would need a learner built for it (a Q-learner with a critic, as in RLPD/SAC-discrete), not PPO with replay. The slow on-policy regime stays the best adaptation method at about 40 fights.

## New engines (Dec 4): toward many souls games

Aryan, Dec 4: "expand to more arenas than just godot, learn many different souls games" and "add 5-10 more different games/research environments. make sure theyre comparable to real games like elden ring".

| # | environment | licence | like Elden Ring? | status |
|---|---|---|---|---|
| 1 | our Godot arena2 | ours | souls-like | baseline |
| 2 | FootsiesGym (C port) | GPL-3 | 2D footsies: spacing, whiff punish | wrapper `scripts/footsies_arena.py`, 4 scripted opponents, training from scratch |
| 3 | Rotten Souls (Three.js browser) | MIT | 3D souls-like boss | RL bridge working (`engines/rotten_souls/`), 190 steps/s headless |
| 4 | Cat's Godot 4 souls-like template | public domain | souls-like systems | next |
| 5 | Godot 4 third-person combat prototype | MIT | Sekiro-style posture/deflect | needs Blender for model import |
| 6 | Craftium (Luanti) | open | 3D survival combat | planned |
| 7 | ViZDoom | open | 3D FPS combat | planned |
| 8 | MuJoCo duel arena (ours) | open | physical bodies | planned |
| 9 | Veloren | GPL | 3D ARPG bosses | stretch |

Real Elden Ring / DS3 via SoulsGym only with copies Aryan owns.

First Rotten Souls probe: a scripted "walk at the boss and press light 20% of the time" policy killed the boss in 202 steps at 62% HP. This boss is much easier than ours, which is useful as an easy end of the difficulty range.

## X1: first from-scratch runs in the new engines (Dec 4)

Same slow-regime PPO everywhere: full batch, 3 epochs, lr 2e-4, MLP 256×2.

**Footsies** (16 parallel games, 3000 fights per opponent). Win rate per decile of fights:

| opponent | first win | rolling-50 ≥ 50% at fight | deciles 1 → 10 |
|---|---|---|---|
| BattleAI (port of the official bot) | 5 | 87 | 0.43 0.43 0.49 0.52 0.54 0.53 0.57 0.60 0.55 0.59 |
| turtle (blocks, punishes whiffs) | 1 | 101 | 0.51 0.75 0.80 0.87 0.95 0.92 0.96 0.98 1.00 1.00 |
| rush | 1 | 51 | 0.83 0.82 0.84 0.82 0.84 0.90 0.87 0.87 0.90 0.91 |
| random | 1 | 51 | 0.47 0.53 0.58 0.52 0.60 0.60 0.65 0.71 0.68 0.70 |

**Rotten Souls, hard variant** (rldmg 2.5, rlcd 0.6, rlspd 1.2; a random policy wins 0 of 19). 4 browser instances, 402 fights:

| measure | value |
|---|---|
| first win | fight 8 |
| deciles 1 → 10 | 0.03 0.07 0.03 0.07 0.10 0.10 0.17 0.30 0.28 0.42 |
| still climbing at fight 400 | 42% (last 50 fights) |

**Reading.**
- Footsies' BattleAI port is weak: an untrained policy already wins about 45%, and PPO only reaches about 59% in 3000 fights. Spacing and whiff-punishing need many more fights or a better learner.
- The turtle bot is learned perfectly in about 1000 fights.
- Rotten Souls hard is learnable from scratch in hundreds of fights (first win at 8), unlike our arena's boss 10 (0 of 583). Our boss is the hardest of the engines so far, which is useful: the engines span a difficulty range.
- No cross-engine transfer yet. Each engine has its own observations and actions, so a shared agent needs a game-agnostic interface. That is the next architecture step: per-game adapters into a shared core, trained on several engines, with one held out.

## X2: one agent across games, holding out Rotten Souls (Dec 4)

**Shared interface** (`scripts/multigame.py`). In every game the agent receives:
- 14 semantic inputs, stacked over 4 frames: distance, the opponent's offset in my frame, whether it faces me, whether it's attacking, how much of its wind-up has elapsed, whether its active window is open, both health bars, my stamina, and whether I'm busy, evading, attacking or the opponent is staggered.
- That game's own raw features, through a small per-game adapter.

It acts through 54 semantic actions: 9 opponent-relative directions × 6 buttons (none, evade, light, guard, heal, heavy), each mapped to whatever the game has. The core (MLP plus policy and value heads) is shared across games.

**Step 1: our arena's skill into the shared agent** (`scripts/distill_godot.py`). The teacher is abl_ffnoprev on boss 10 real variants: 40 teacher fights, then 2 DAgger rounds.

| attempt | student test wins |
|---|---|
| first try, 20 actions (no guard/heal, diagonals merged) | 0/20 |
| teacher's own actions pushed through that 20-action map | 0/10 (teacher with raw actions: 10/10) |
| 54 actions, after BC | 7/20 |
| 54 actions, after DAgger round 1 | 15/20 |
| 54 actions, after DAgger round 2 | 14/20 |

The teacher relies on guard (button 3) and heal, so a reduced action set destroyed its skill. With the full set the shared agent holds about 70%, matching the teacher.

**Step 2: held-out game.** Rotten Souls hard (never seen), 4 browser instances, 300 fights, seed 1. The transfer arm keeps the distilled core and starts a fresh zero adapter. Wins per 30 fights:

| arm | first win | rolling-30 ≥ 30% at fight | wins / 300 | wins per 30 fights | damage dealt, first 30 fights |
|---|---|---|---|---|---|
| scratch | 23 | 231 | 46 | 2 3 3 1 3 5 6 8 6 9 | 0.52 |
| transfer from our arena | 9 | **68** | **127** | 2 5 16 15 16 23 22 19 9 0 | 0.13 |

**Reading.**
- Skill from our arena carries into a different game built on a different engine by a different author. The agent learns the new boss about 3.4× faster (30% reached at fight 68 vs 231) and wins 2.8× as often over 300 fights, peaking at 23/30.
- It starts worse (damage 0.13 vs 0.52): our arena's habits such as guarding and healing do nothing in Rotten Souls and have to be unlearned first.
- It then collapses after about fight 240 (0/30 in the last bin). This is the same late instability as the continued-training decay (H45, H47), so keeping the best checkpoint by held-out evaluation is needed.
- One seed per arm; seed 2 is running.

### X2 seed 2

| arm | first win | rolling-30 ≥ 30% at fight | wins / ~300 | wins per 30 fights |
|---|---|---|---|---|
| scratch | 22 | 267 | 43 | 2 2 1 4 1 1 8 5 7 11 |
| transfer | 17 | **60** | **178** | 2 9 9 10 14 24 22 26 30 30 |

Seed 2 confirms seed 1, and this time there's no collapse: transfer reaches 30/30 wins per 30 fights by fight 270.

| measure (2 seeds) | transfer | scratch |
|---|---|---|
| fights to a 30% rolling win rate | 68, 60 | 231, 267 |
| wins over 300 fights | 127, 178 | 46, 43 |

So skill from our arena makes a different souls game about 4× faster to learn.

### X3: holding out Footsies (2D fighting game)

Transfer arm: the core from X2 seed 2 (our arena distillation + Rotten Souls RL) with a fresh Footsies adapter. Scratch arm: the same agent from random weights. 8 games vs the BattleAI port, 2000 fights each. Wins per 200 fights:

| arm | 1-200 | 201-400 | 401-600 | 601-800 | 801-1000 | 1001-1200 | 1201-1400 | 1401-1600 | 1601-1800 | 1801-2000 | total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| scratch | 92 | 92 | 101 | 101 | 89 | 94 | 91 | 102 | 101 | 93 | 956 |
| transfer | **0** | 40 | 72 | 94 | 115 | 109 | 119 | 125 | 121 | 106 | 902 |

**Reading.** Transfer into a very different game is double-edged:
- **Strong negative transfer at first.** The souls core loses all of its first 200 fights. Its 3D boss-fighting habits (evade, guard, wait for wind-ups) are wrong in a 1-D footsies game against a bot that whiff-punishes.
- **A higher ceiling afterwards.** From about fight 800 it settles around 57-62% while scratch stays flat around 47%. Through the shared interface, scratch never learns Footsies at all; the dedicated Footsies agent in X1 reached 59%.

Net: transfer helps a similar game (Rotten Souls: about 4× faster), and in a dissimilar one costs about 600 fights of unlearning before it ends up better. That makes the case for training the core on several games at once, so it doesn't commit to one game's habits. Joint multi-game training is the next step.

### Joint run 1: three games at once (godot ×2, Rotten hard ×2, Footsies battleai/turtle/rush)

Init from the distilled shared agent (our arena teacher, about 70% on boss 10), 600k steps, about 2,500 fights. Rolling-50 win rates at the end: Rotten hard **1.00**, our arena **0.30** (down from about 0.70), Footsies **0.00**.

**Diagnosis.** Advantages were normalised over the whole batch. Rotten's dense damage rewards (±20 per bar, ±5 at the end) dwarf Footsies' ±1 and swamp the arena's, so one game took over the core and the other two were forgotten or never learned. Fix: `--pergame` normalises advantages within each game and scales each game's value loss by its return variance. Joint run 2 (same setup + `--pergame`) is running. multigame.py now also keeps a `_best.pt` checkpoint by the mean win rate across games.

### Engine 4: Cat's Godot 4 souls-like template (public domain)

Bridge in engines/cats_souls. A first random baseline looked absurdly easy (23/37 wins). Logging fight lengths showed why: with 3 copies running, the level rebuilt its enemy after our reset, the bridge lost the node, and a vanished enemy counted as dead. These were fake one-step wins. Fixed: re-acquire the enemy, never report a vanished one as a win, and kill Godot with its Python parent (orphan processes had been holding ports).

Random policy after the fix, medium knobs (enemy HP ×4, enemy attack cooldown ×0.5, player HP ×0.5): **0/30 wins**, best damage dealt 30%. That makes it a fair held-out target. X4 (joint-run-1 core + fresh adapter vs scratch, 300 fights each) is running.

### Joint run 2 (`--pergame`): no fix

Same as run 1, plus per-game advantage normalisation and value scaling. After 600k steps: Rotten **0.98**, our arena **0.10** (worse than run 1's 0.30), Footsies **0.00**. Footsies has 1 win in about 2,600 Footsies fights across both runs, even against the turtle bot, which a from-scratch Footsies agent beats 100% of the time. I checked the action mapping empirically: p1 action 1 is back and 2 is forward, so the mapping is correct. Reward scale was not the problem. The joint core sits in a cautious souls mode (keep distance, guard, evade). In Footsies that means rounds end on time without a hit, so the agent never sees a win to learn from. Rotten, which rewards exactly that mode, keeps pulling the core back.

### X4: holding out Cat's template (medium knobs), 3 copies each

| arm | fights | wins | mean damage dealt per 30 fights |
|---|---|---|---|
| scratch | 301 | 0 | 0.07 0.06 0.05 0.05 0.07 0.03 0.06 0.02 0.03 0.04 0.00 |
| transfer (joint-1 core + new adapter) | 157 so far | 0 | 0.00 for every block |

**Negative result.** Within 300 fights neither arm wins. Transfer is worse than scratch: it never lands a hit. In the video (videos/cats_x4_early.mp4) it backs away from the enemy and into walls, the same cautious mode as in Footsies. Scratch at least trades a few blows.

**Conclusion so far.** The core transfers well when the target game rewards its style (Rotten: 4× faster than scratch). It transfers badly when the target game first needs aggression or exploration (Footsies, Cat's). Next: (a) an optimistic exploration bonus or engagement curriculum when a new game is added, (b) mix the training games so that "back off" isn't always right, and (c) easier Cat's knobs as a stepping stone.

## Reset (Dec 5): SoulsSim, a research-grade batched sandbox, and a planning agent

Aryan watched the clips and judged the agent "not actually smart". It had no plan, ran into walls and just moved forward. The other arenas looked unrealistic. He asked for a research-grade sandbox, a smarter agent with a new architecture and training method, and real training. What changed:

**SoulsSim (souls_sim/sim.py).** A torch-batched duel simulator that runs thousands of fights in lockstep: about 300k agent-steps/s with 4,096 fights on 4 CPUs, and the same code runs on GPU.
- Frame-timed souls mechanics at 30 Hz: wind-up, held (delayed) wind-up, active and recovery frames; combos with short gaps; a gap-closer; arc and AoE hitboxes; tracking during wind-ups.
- Player side: rolls with i-frames, light and heavy attacks with startup and recovery, guard with chip damage and guard break, stamina, a 48-frame punishable heal, hitstun, stance break and riposte, walls.
- Procedural bosses: every fight samples a moveset, combos, speeds and aggression. Bodies and control maps can also be procedural.
- Moves are never labelled. The agent sees a per-move random "animation" pose vector and must learn what each pose means, as a human learns from animations.
- Held-out bosses are fixed ids ≥ 10^6.

**Validation.** Random policy: 0.4% wins. Scripted expert reading the true boss state: 45-54%. The game is hard but fair.

**Behaviour probes (souls_sim/probes.py), held-out bosses:**

| agent | win | dodge normal | dodge delayed | punish | heal safe | wall time | hits/min |
|---|---|---|---|---|---|---|---|
| random | 0.01 | 0.15 | 0.10 | 0.19 | 0.56 | 0.14 | 24 |
| scripted expert (privileged) | 0.54 | 0.99 | 0.98 | 0.29 | - | 0.02 | 0.4 |
| PPO-GRU @5M | 0.06 | 0.03 | 0.01 | 0.26 | 0.70 | 0.00 | 24 |

**Planning agent (souls_sim/planner.py):**
- a GRU belief over the boss;
- boss-model heads trained on privileged labels (time until the swing lands, segment);
- a latent world model (MuZero/EfficientZero-style K=5 unroll: reward, value, action, latent-consistency losses);
- batched lookahead at decision time (top-6 actions × 4-step imagined rollouts).

The imagined line is the agent's plan and is drawn in videos. Trained with PPO plus the model losses on the same data.

**3D render (souls_sim/render.py + godot_arena2 mode=replay).** Sim fights are replayed in the Godot arena with real character animations. Boss clips are time-warped so the swing's active frames line up with the sim's, a held wind-up holds the pose, and the agent's plan and its read of the boss are drawn on screen.

**Early learning curves** (held-out win rate; same simulator, both with every fight on a fresh boss):

| steps | PPO-GRU | planner (prior) | planner + search |
|---|---|---|---|
| ~3.3M | 0.06 | 0.10 | 0.13 |
| ~5.2M | 0.055 | 0.105 | |
| ~7.9M | 0.07 | | |

So far the planner learns about twice as fast per step, and search adds on top. Runs continue to 100-200M steps.

### Ablations: what made the planner learn faster? (v1 rules, held-out win rate, 1 seed each)

| steps | full (aux + world model) | no world model (aux only) | no aux (world model only) | plain (neither) | PPO-GRU (2048 envs) |
|---|---|---|---|---|---|
| 6.6M | 0.14 | 0.16 | 0.15 | 0.37 | ~0.07 |
| 8.5M | 0.18 | 0.38 | 0.23 | 0.56 | ~0.07 |
| 12.5M | 0.34 | 0.62 | 0.40 | 0.56 | ~0.10 |
| 16-20M | 0.50-0.63 | 0.72-0.73 | | | ~0.12 |

**Honest reading.**
1. Most of the gain over the PPO baseline is the training setup, not planning. Same network family, 1,024 envs instead of 2,048 (twice the updates per sample), LayerNorm latent. The plain variant gets to 56% by 8.5M steps.
2. The world-model losses slow learning (full < no-WM at every point), and decision-time search with the learned model never beats the prior: 0.32 vs 0.50 at 16M, ties when regularised toward the prior.
3. The boss-reading heads look mildly helpful late: no-WM is the best run, at 74% by 22M. Plain plateaus around 56%, but that needs more seeds.

So the "planning" part is not validated yet. The model is accurate enough to shape features, but not to choose actions. Next: use the simulator itself as the planner during training (expert iteration). Search over cloned sim states finds smart lines, such as punishing recoveries and backing off to heal, and the network distils them. At test time the network plays alone.

### Rules v2 continuation (planner from the v1 checkpoint, +36M steps)

Held-out win rate went from 0.40 at the switch to 0.50-0.59, and it plateaus. Same training-from-the-prior effect as before; probes still show little punishing.

### Expert iteration with a simulator-search teacher: negative

The teacher tries the prior's top-6 actions 1 s ahead in cloned simulators and follows the prior after that. It wins 94% of held-out v2 fights, against 52% for the prior. Distilling it hurts, though. From the same start (no-WM agent, 24M steps), +3M steps under v2:

| steps (M) | 0.33 | 0.98 | 1.97 | 2.95 |
|---|---|---|---|---|
| RL only (control) | 0.43 | 0.54 | 0.62 | 0.61 |
| + distil teacher (weight 0.1) | 0.43 | 0.41 | 0.50 | 0.51 |
| + distil teacher (weight 0.5) | 0.30 | 0.29 | 0.34 | - |

**Why (best guess).** The teacher is privileged: its clones carry the boss's exact moveset and timing parameters, which the agent can only infer. Its choices depend on information the student can't see, which is the classic imitation gap, so imitating them adds noise.

**Implication.** This is the proposal's own thesis. Planning has to run over the agent's *belief* about the boss: sample candidate bosses from a posterior inferred from what it has seen, and simulate those. Planning over the true boss doesn't transfer. Next step: a particle belief over boss parameters (SMC on observed poses and timings), with sim-search over the particles.

### How much is planning worth, as a function of how well the agent knows the boss? (v2, 64 held-out bosses)

Same sim-search planner (top-6 actions, 1 s lookahead), but the clones get a *belief* about the boss instead of the true parameters. Each timing and geometry parameter (wind-up, hold, active, recovery, gap, reach, arc, lunge, damage, tracking) is multiplied by lognormal noise with spread σ, or redrawn from the prior.

| boss knowledge | exact | σ = 0.05 | σ = 0.15 | σ = 0.30 | σ = 0.60 | generic prior boss | no planning (network) |
|---|---|---|---|---|---|---|---|
| win rate | **0.94** | 0.86 | 0.70 | 0.61 | 0.45 | 0.41 | 0.52 |

**Reading.** Planning pays only if the boss model is accurate. Timings must be known to within about 15% for the planner to beat the network clearly. With a vague model (σ ≥ 0.6, or a typical boss) planning is *worse* than instinct. This quantifies the proposal's central claim: reading the boss (system identification) is the bottleneck, and the planner is only as good as the read. It also explains why distilling the exact-boss teacher failed. Next: an online boss estimator that learns each move's timings from what it sees, then plans with its own estimate. The question is how many encounters it takes to get σ down to about 0.15.

### Which boss knowledge does planning need? (sim-search, everything else redrawn from the prior, v2, 64 bosses)

| known exactly | timings | timings + combos | geometry (reach, arc, lunge, tracking, AoE) | timings + combos + geometry |
|---|---|---|---|---|
| win | 0.42 | 0.63 | 0.47 | **0.92** |

All three are needed. Damage, walking speed, aggression and input reading don't matter for planning.

### Online boss reader + planner: fights to read a new boss (v2, 8 consecutive fights per boss, 2 sets of 32 held-out bosses)

The reader (souls_sim/reader.py) learns from observation:
- each move's timings, measured the first time it is seen;
- hold ranges, by an unbiased max estimate;
- the observed combo sequences, with continuations of the combo in progress sampled from the matching observed ones;
- tracking.

Geometry is taken as visible on first sight. Unseen moves and combos come from the prior. The planner simulates its own estimate of the boss.

| mean win over 8 fights | set A | set B | pooled |
|---|---|---|---|
| instinct (network only, greedy) | 0.625 | 0.680 | 0.65 |
| **reader + planner** | 0.691 | 0.746 | **0.72** |
| fair oracle (exact parameters; future random draws unknown) | 0.848 | | 0.85 |
| cheating oracle (also knows the swing's hold and the combo in progress) | 0.902 | | 0.90 |

**Reading.**
1. Reading the boss and planning with that estimate adds about 7 points over instinct on both sets.
2. Most of the read happens inside the first fight: the reader has seen 4-5 of 6 moves by its end. So the curve over fights is flat (fight 1 already 0.66-0.72), not a slow climb.
3. It closes about a third of the gap to the fair oracle. The rest is unseen moves and combos, imprecise hold ranges and recoveries (phase-2 speed-up), and tracking.

Video: videos/sim_reader_planner.mp4. Two close losses on a held-out boss, the first with the boss at 2% HP; the plan and the number of moves learned are on screen.

### Distilling the reader-planner (non-privileged teacher): also negative

Same setup as the privileged teacher, but the teacher plans with the reader's estimate. In training every fight is a new boss, so the reader starts each fight knowing nothing. Over +3M steps under v2, held-out win stays at 0.37-0.42, against 0.61 for RL alone.

The likely cause is different from the privileged case. Early in each fight the teacher is planning against a vague boss, and the knowledge curve above shows that is *worse* than instinct (0.41-0.45 vs 0.52). The student is being pulled toward a weaker policy most of the time.

**Takeaway.** Planning with the boss reader belongs at decision time, once the read is good. Distilling it into the reflexes doesn't work here. The practical agent is instinct (RL network) + boss reader + planner at test time. Long instinct training continues under v2 (main_v2).

### Hybrid: plan only for moves already read (v2, 8 fights × 32 bosses, 2 sets)

When the boss is mid-move and the reader has seen that move before, the agent plans with its estimate. Otherwise it uses instinct. This avoids the planning-with-a-vague-model regime.

| mean win | set A | set B | pooled |
|---|---|---|---|
| instinct | 0.625 | 0.680 | 0.65 |
| reader + planner (always plan) | 0.691 | 0.746 | 0.72 |
| **hybrid (plan when read)** | 0.723 | 0.762 | **0.74** |
| fair oracle | 0.848 | | 0.85 |

Hybrid helps most in fight 1 (0.63/0.72 vs 0.56/0.69 for instinct) and closes about 45% of the instinct-to-oracle gap.

### Laptop GPU run (RTX 500 Ada), 300M steps from scratch, v2 rules
7.7k steps/s, 10.8 h. Held-out win plateaus at 0.54-0.56 from about 200M steps, the same level as the CPU instinct runs. More RL steps alone don't raise the ceiling, so the gains come from reading the boss and planning.

### GPU network (300M steps from scratch) under reader + planner (set B, 8 fights × 32 bosses)
Instinct 0.52, hybrid **0.43**. Planning *hurts* this network, even though it helped the 24M CPU network (0.68 → 0.76) on the same bosses. Sim-search scores lines by the network's own rollout policy (greedy) and value at 1 s. My guess is that this network's greedy rollouts or value estimates are poorly calibrated for imagined continuations, which would make planning only as good as the policy and value it bootstraps from. To check: rollouts with sampled actions, a longer horizon without the value, and value calibration on clones.

### New controls, attempt 1 (from scratch): negative
A fresh random control scheme every fight (stick rotated by k·45°, maybe mirrored; buttons shuffled), training from scratch, 40M steps: held-out (unseen schemes) win rate 0.00-0.01, and damage never rises above the random level. With-prev-action arm crashed on an eval bug (fixed). Remapped controls on top of an unknown boss are too hard to discover from zero. Attempt 2 fine-tunes the boss-fighting prior instead, with and without seeing its last press and the movement it caused (new inputs start at zero weight).

### New controls: what works and what doesn't (v2, from the 24M prior)

| setting | result |
|---|---|
| zero-shot on a remapped scheme | 0.00 |
| fresh full remap every fight (stick + buttons), from scratch, 40M steps | ~0.00 |
| same, fine-tuned from the prior, with or without seeing its last press and the movement it caused, 10M steps | ~0.00 |
| fresh **button** shuffle every fight, with or without last press, 10M steps | ~0.01 |
| **one fixed** new button shuffle, fine-tuned | 0 → 0.50 by ~4.9M steps, **0.61** at 5.9M (prior on normal controls: 0.55) |

**Reading.** The agent can relearn a new control scheme by RL. It takes about 5M steps (tens of thousands of fights), which is slow compared with a human's few minutes. It can't yet work out a fresh scheme inside a single fight. Every fight with a new scheme is a fight against an unknown boss *and* unknown buttons, and RL never gets enough signal from that to discover the in-context strategy ("try a button, see what it does"). The next thing to try is an explicit control-identification step: a few seconds of probing presses at the start of a fight, and a mapping inferred from (press → state change) that remaps the policy's intended actions. This mirrors the boss reader: a reader for the controls instead of a learned in-context skill.

### Controls reader (souls_sim/ctrl_reader.py): new controls solved in about 4 seconds of play
At the start of each fight the agent probes:
- stick direction 1, then 3: the movement relative to the boss gives rotation and mirroring;
- buttons 1, 2, 3, 5 one at a time: the body state that results gives roll, light, guard or heavy. The last button is heal, so no flask is wasted.

After that, the instinct policy's intended actions are remapped through the inferred scheme. Results: 128 held-out bosses, v2 rules, a fresh unseen scheme per fight.

| | win | damage |
|---|---|---|
| normal controls (reference) | 0.50 | 0.83 |
| remapped, no reader | 0.00 | 0.12 |
| **remapped + controls reader** (stick + buttons) | **0.37** | 0.65 |
| remapped + controls reader (buttons only) | 0.36 | 0.66 |

The scheme was inferred exactly in 100% of fights, after 4.1 s of probing on average. The remaining gap to 0.50 is the cost of probing in front of an aggressive boss: 4 s of not fighting, and hits taken while testing guard or heavy. RL alone took about 22k fights to relearn one fixed scheme. The reader handles any scheme within the first fight.
Safer probing (pause button tests while the boss is mid-swing within 5 m, backing away instead) is *worse*: 0.23 wins, 6.2 s of probing, 25% of fights never finish probing. Stricter versions are worse still (0.09). The boss closes in faster than you can hide, so probing quickly beats probing carefully.

### Why planning hurt the GPU network: it degrades faster under model error

Sim-search with the GPU network (300M steps) vs the CPU network (24M), same 64 held-out bosses, v2, boss parameters perturbed by σ:

| σ | exact | 0.15 | 0.30 | instinct |
|---|---|---|---|---|
| CPU 24M network | 0.94 | 0.70 | 0.61 | 0.52 |
| GPU 300M network | 0.91 | 0.61 | 0.50 | ~0.52 |

With exact knowledge both plan equally well, so the GPU network's rollout policy and value aren't broken. Its planning loses more per unit of boss-model error. At σ=0.3 it's already at instinct level, and the reader's estimates sit around that error level early on. A plausible cause is that the long-trained policy is sharper (lower entropy). Its greedy rollouts then commit to exact timings, which punishes estimate errors. Planning with an imperfect reader favours a softer rollout policy. To check next: sampled or tempered rollouts, and averaging over several boss particles.

### Robust planning: average each candidate over several imagined bosses (the core result so far)

Same hybrid reader-planner (24M CPU network, v2, 8 consecutive fights per held-out boss). Each candidate action is now scored by its mean return over P sampled bosses: the reader's estimate plus prior draws for what it hasn't seen, random holds, and combo continuations.

| win per fight index | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | mean |
|---|---|---|---|---|---|---|---|---|---|
| set A instinct | .56 | .69 | .72 | .66 | .56 | .59 | .59 | .63 | 0.63 |
| set A hybrid, P=1 | .63 | .78 | .78 | .78 | .59 | .72 | .72 | .78 | 0.72 |
| **set A hybrid, P=4** | .72 | .81 | .88 | .84 | .78 | .81 | .81 | .84 | **0.81** |
| set B instinct | .69 | .69 | .69 | .66 | .75 | .69 | .63 | .66 | 0.68 |
| set B hybrid, P=1 | .72 | .72 | .75 | .81 | .75 | .78 | .72 | .84 | 0.76 |
| set B hybrid, P=4 | .69 | .91 | .94 | .84 | .88 | .81 | .97 | .84 | 0.86 |
| **set B hybrid, P=8** | .75 | .81 | .91 | .94 | .88 | .97 | .91 | **1.00** | **0.89** |
| set A fair oracle (exact boss, P=1) | | | | | | | | | 0.85 |

**Reading.**
1. Planning over a *distribution* of bosses consistent with what has been seen, rather than a single guess, adds 9-13 points over single-guess planning. Total gain over instinct: +18 to +21 points.
2. There is now a learning curve across fights: about 0.72 in fight 1, climbing to 0.85-1.00 by fights 3-8, as the reader fills in moves and combos.
3. It matches or beats the single-sample oracle that knows the boss exactly, because averaging over random holds and combo branches also handles the boss's own randomness. On this sim, "fights to learn a new boss" is about 2-3 to reach 85-90%.
4. With 4 particles the GPU network gets back to instinct level (0.43 → 0.55); the sharper network still plans worse.

This is the proposal's thesis in working form: a Bayesian-style belief over the boss (reader + prior), with decisions taken by simulating that belief.

### Robust reader-planner, 3D video (Dec 6)
Boss 1000702, which the single-particle reader-planner had lost both fights against. P=8 robust planner, 3 fights in a row:
fight 1 time-out (boss at 35% hp), then fight 2 WIN in 40 s and fight 3 WIN in 44 s. Video: videos/sim_robust_planner.mp4.
Replication: set A P=4 0.81 vs instinct 0.63; set B P=4 0.86, P=8 0.89 (0.75 in fight 1 rising to 1.00 in fight 8).

### Unknown controls + unknown boss (Dec 6)
A fresh held-out control scheme every fight, held-out bosses (set A, 32 bosses x 8 fights). Controls reader probes at each fight start.
- instinct after probing: 0.40
- boss reader + robust planner (P=4) after probing, imagining in intended actions: 0.64 (peaks 0.78 in fight 4)
- same planner with normal controls: 0.81. The gap is the ~4 s of probing each fight (boss hits during it) and no carry-over of the scheme.
Script: scripts/souls_ctrl_planner_eval.py; sim_search gained ident_ctrl.

### New bodies with the reader-planner (Dec 6)
Random embodiment each fight (nimble duelist to heavy greatsword; the net was trained only on the knight), held-out bosses set A, 32 x 8 fights.
- instinct: 0.49
- boss reader + robust planner (P=4): 0.70 (0.50 in fight 1, 0.78-0.81 by fights 2-5). Knight with the same planner: 0.81.
The planner imagines with the agent's own body stats (proprioception), so it adapts its timing to the new body without retraining.

## Play-style audit and the anti-cheese pass (Dec 6, rules v3)
Aryan: "find flaws in the actual playing, playstyle, etc and compare it to real humans. the arena and bosses still arent
realistic. i notice many ways we're cheesing the bosses". Tool: `python -m souls_sim.audit` (frame-level stats, same
features as the Elden Ring footage reference in H3). Held-out bosses, rules v2.

| stat | human (ER footage) | instinct | reader + robust planner |
|---|---|---|---|
| boss strikes / min | 16.4 | 27.9 | 27.4 |
| rolls / strike | 0.49 | 1.02 | 0.99 |
| attacks / strike | 0.63 | 0.52 | 0.60 |
| roll lead (s) | 0.3 | 0.43 | 0.43 |
| punish delay (s) | 1.0 | 0.40 | 0.80 |
| attacks / opening | 0.61 | 0.41 | 0.36 |
| openings left alone | 58% | 63% | 68% |
| idle share | 37% | 48% | 32% |
| hits taken / min | 1.8 | 8.6 | 7.9 |
| heals / min | 0.86 | 4.5 | 4.4 |

Cheese indicators (planner): 61% of all damage comes from posture breaks (16% hits on a broken boss + 45% ripostes);
39% of boss swings hit empty air because the boss swings from out of reach; 12% of damage lands on a boss that is just
walking; 9% of the time hugging the wall; 13% in the 4.2-5.5 m band where the boss never attacks.

Cheeses and unrealistic rules found (code + stats) and the v3 fix for each:
1. Zero reaction time (acts on the frame it sees the wind-up) -> 0.2 s from press to body, pending presses visible.
2. Posture bar visible and breaks after ~6-10 light hits; riposte x3.5 -> posture hidden, 2.5x tougher, riposte x2.5.
3. Boss picks combos at random regardless of reach; dead zone 4.2-5.5 m -> picks a combo whose opener can reach, gap closer from range.
4. Boss never chases; walks 1.6-3 m/s like the player -> runs (x1.9) when the player backs off.
5. Player attacks auto-track the boss for their whole duration and hit from any facing -> track only in the first half of startup, must face within ~50 deg.
6. Random delayed swings (hold drawn fresh each swing) are unlearnable under real reaction times -> each move's delay is part of its animation (fixed +-10%), as in souls games.
7. Panic rolls on the wind-up are free -> bosses may delay onto a roll started >0.37 s early (chance scales with the boss's read).
8. Same flat 12 m circle every fight -> radius 9-15 m per boss.
9. Phase 2 only 15% faster -> 20% faster and 25% less idle time.
10. 120 s timeout used as a soft loss -> 300 s.
Not yet fixed (next): no obstacles or camera, poses are random vectors rather than body animation, no grabs/unblockables/ranged moves.

Scripted privileged expert (reacts at a fixed lead): v2 20-27%; v3 5% (latency alone 23% once it rolls 16 frames ahead).

### Training and testing on v3 (Dec 6)
- v2 network fine-tuned straight on v3 stalled at ~1-2% wins (it learned to walk backwards out of every swing; fixed with
  ~60% backpedal speed and homing lunges, still stalled). Curriculum on difficulty: 0.6 -> 88% held-out, 0.8 -> 36%, 1.0 -> ~7-11%.
- Reader + robust planner (P=4), 32 held-out bosses x 8 fights: **0.28 vs 0.11 instinct** (rising 0.25 -> 0.34);
  fair oracle 0.42, exact-boss oracle 0.53. The reader needed v3 fixes first (fixed per-move delays estimated from the
  shortest one seen, hidden posture replaced by a prior in its imagination, phase-2 speed): before them 0.12.
- Audit on v3 (planner): the old cheeses are gone (posture 30% of damage vs 61%), but a new un-human style appeared:
  it kites. 62% of the time far from the boss, 79% of boss swings whiff out of reach, 31% of time on the wall, 1.5 rolls
  per boss strike (human 0.5), 0.08 attacks per strike (human 0.63), and most fights run to the 300 s limit. Video excerpt:
  videos/sim_v3_kiting_excerpt.mp4. Cause: with a 0.1 s step and gamma 0.995 the time-out penalty is invisible, so
  avoiding damage beats committing. Next: a small per-step cost (v3 "clock", 1.2 over 300 s) in training.

### Closing the kiting style (Dec 6-7)
Fixes tried in order, each re-audited (instinct, held-out bosses; gap = mean |log ratio| to the human over 7 features):
| change | win | far share | rolls/strike | attacks/strike | human gap |
|---|---|---|---|---|---|
| v3 first train (d1.0) | 0.06 | 0.73 | 1.61 | 0.06 | 1.59 |
| + per-step clock cost | 0.16 | 0.67 | 1.69 | 0.10 | 1.32 |
| + stamina refill delay, boss presses a distant player | 0.22 | 0.68 | 1.62 | 0.10 | 1.25 |
| + win-first reward | 0.16 | 0.62 | 1.41 | 0.08 | 1.19 |
| + boss swings step in 1-4 m, boss answers pokes (d0.8) | 0.25 | 0.57 | 2.20 | 0.36 | 0.80 |
| + style prior from ER footage (piKL reward, lam 0.03) (d0.8) | 0.21 | 0.34 | 1.33 | 0.37 | 0.66 |
| same + reader/planner (d0.8) | 0.27 | 0.17 | 1.06 | 0.56 | **0.43** |
(human 0.49 rolls/strike, 0.63 attacks/strike; v2 cheese-era planner gap 0.31.)
The bigger boss lunges plus poke counters make full difficulty very hard (instinct ~2% after 20M steps), so the latest
numbers are at difficulty 0.8. Reader + planner on that setup, 32 held-out bosses x 8 fights: **0.32 vs 0.20 instinct**.
Remaining un-human traits: it trades hits into boss wind-ups (45% of damage) and so takes 12.7 hits/min (human 1.8) and
drinks 4.8 flasks/min (human 0.9). Video: videos/sim_v3_style.mp4 (3 fights, losses with boss HP left 68% -> 38% -> 19%).
- Stronger style prior (lam 0.08, +10M steps): worse, not better. Instinct win 0.17, idle share 0.98 (the prior's
  "stand still" mass dominates), still 52% of damage during boss wind-ups, 10.9 hits/min. lam 0.03 stays the default.

### Trading into wind-ups: two fixes that backfired (Dec 7)
- Counter-hit damage (x1.5 when hit mid-attack): the agent stopped trading but went straight back to kiting
  (78% far, 46% on the wall, 3.5 rolls per strike), 4-8% wins. Now opt-in (V3_OFF="").
- Dodge-then-punish shaping (bonus for hits in the boss's openings and clean roll dodges, --punish 0.5), with or
  without counter-hits: also kiting; the roll-dodge bonus rewards rolling away. Sampled play: 61% far, 2.4 rolls/strike.
- Note: earlier audits use greedy (argmax) actions; the style-prior agent with sampled actions looks the same as greedy
  (30% far, 1.2 rolls/strike, 0.46 attacks/strike, 12 hits taken/min), so the conclusions hold.
Best setup stays: v3 at difficulty 0.8 + footage style prior (lam 0.03), checkpoint v4s_d08.pt.
- Key check: the exact-boss planner (oracle sim-search, d0.8) also trades: 56% wins, 44% of damage during boss
  wind-ups, 12.3 hits taken/min, 4.8 flasks/min. So trading is close to optimal under the current balance, not a
  learning failure. With counter-hits on, the oracle (whose prior was trained without them) drops to 19% and still trades.
  The remaining gap to humans is game balance (how much a boss hit costs vs a player hit, flasks), not cheese.
- Correction (same day): the "trading" is mostly not trading. With boss hits x1.5 (opt-in "balance") the oracle drops
  to 19% and still shows ~50% of damage "during wind-ups", and the same holds when the planner is forbidden to start
  any attack during a wind-up (oracle_notrade). So that damage comes from attacks started earlier (while the boss walks
  or recovers) that land as the boss starts its next move, often because the boss reads the attack and answers it
  (input reading). The real gap to humans is choosing when to attack: openings left alone 63-79% (human 58%), attacks
  per opening 0.2-0.4 (human 0.61), so most of its attacks are outside openings and get answered.
  "balance" and "counterhit" are opt-in; defaults unchanged.

### Attack timing: ER-length openings + opening teacher (Dec 7, "v5")
Diagnosis: end-of-combo recovery was 0.6-1.5 s; after a 0.2 s reaction and a ~0.33 s attack startup most openings could
not be punished, so attacking in them rarely paid. v3 "openings": recovery x1.3 + 6 frames (~1-2 s, ER-like). Zero-shot
this alone raised the style-prior agent from 0.23 to 0.34 (d0.8). A privileged training-only teacher (`opening_teacher`,
--open_bc 0.5: light attack inside an opening when it can land after the input delay, step in when reachable) plus
10M steps at d0.8 (full difficulty still ~5% after 15M more).
- 32 held-out bosses x 8 fights, d0.8: **reader + planner 0.45 vs instinct 0.31** (previous best 0.32 vs 0.20).
- Audit (reader + planner): openings left alone 59% (human 58%), attacks/opening 0.43 (0.61), rolls/strike 0.81 (0.49),
  attacks/strike 0.79 (0.63), punish delay 0.4 s (1.0), 11% of time far, 7% on the wall. **Human gap 0.35** (prev 0.43;
  cheese-era v2 0.31). Still 13 hits taken/min (human 1.8) and 5 flasks/min.

### Review-driven ablation of v5 (Dec 8)
Fixes first: the input read drew its chance every frame for the first 3 frames of a press (~3 draws per attack); now one
draw per press (v3 only). Then 2x2: v3+openings with and without the opening teacher (--open_bc 0 vs 0.5), 2 seeds each,
from the same style-prior start, ~7M steps each (container restart; the ~7M checkpoints are compared). Evaluation: 48
fresh held-out bosses (ids 1002000+) x 8 fights, per-boss win rate, 95% bootstrap CI over bosses, seeds averaged
(`scripts/souls_stats.py`, dumps in results/stats/).
| | instinct | reader + planner | planner gain (paired) |
|---|---|---|---|
| openings, no teacher | 0.46 [0.36, 0.56] | 0.52 [0.43, 0.62] | +0.06 [0.02, 0.11] |
| openings + teacher | 0.46 [0.36, 0.56] | 0.54 [0.45, 0.64] | +0.09 [0.05, 0.12] |
| teacher effect (paired) | -0.00 [-0.04, 0.04] | +0.02 [-0.02, 0.06] | |
- The v5 gain came from the longer, ER-like openings, not the privileged teacher, which adds nothing measurable. So the
  teacher is dropped (this also removes the concern that it reads the true combo table).
- The reader + planner gain is real but small (+6-9 points, CI excludes 0).
- No learning across fights: late-half minus early-half win rate is -0.08 to +0.10 per run, CIs straddle 0; median
  deaths before the first win 0-1, never won 6-25% of bosses. The planner's advantage is there from fight 1 (its read
  fills within the first fight), not built up over attempts. The earlier "0.75 -> 1.00" curve (v2) does not carry over.
- Absolute numbers are higher than the v5 report (0.31 / 0.45) because of the read fix and a different boss set.

### ER-length fights (Dec 8)
Review note: fights last ~40 s vs 2-4 min in Elden Ring, and the agent takes 13 hits/min (human 1.8). Boss HP x3
("longfight", HP_X): the openings agent wins 0% zero-shot and still 0% after 15M steps. Curriculum: HP x1.5 for 8M
steps -> 9-11% held-out (was 47% at x1), then x2 -> 3-4%. Audit at x1.5: hits taken 2.9/min (close to human 1.8), but
it is back to kiting (73% of time far, 46% on the wall, 3.4 rolls per strike, 0.21 attacks per strike).
Reading: the agent has two modes, aggressive (wins short fights, takes ~7-13 hits/min) and evasive (takes human-like
2-3 hits/min but deals too little damage). It has not learned the human combination of both (dodge late, punish
openings), and a longer fight exposes that. This is the clearest statement of the remaining gap to humans.
"longfight" is opt-in (defaults unchanged).

### Fight review + hard training (Dec 8)
Frame-by-frame logs of 16 fights (reader + planner, openings agent): 146 heavy attacks vs 11 lights; 77 of 128 hits taken
landed during its own heavy; early rolls (0.7-0.8 s) ending just before the strike; rolls on 0 stamina; drinking next
to the boss (14 hits mid-drink); a press almost every 0.1 s (acts like perfect input buffering).
Four arms, 25M steps each from the same start, eval on default v3 rules, 48 fresh bosses x 8 fights, 95% CI over bosses:
| arm | instinct | reader + planner | vs start (planner, paired) |
|---|---|---|---|
| start (openings agent) | 0.47 [0.37, 0.58] | 0.54 [0.45, 0.64] | |
| plain longer training | 0.46 | 0.57 [0.46, 0.67] | +0.03 [-0.03, 0.08] |
| trained with counter damage x1.25 | 0.52 | **0.62 [0.53, 0.70]** | **+0.08 [0.01, 0.14]** |
| late-dodge + punish teacher (annealed) | 0.46 | 0.60 [0.50, 0.69] | +0.06 [0.00, 0.11] |
| both | 0.52 | 0.61 [0.51, 0.71] | +0.07 [0.02, 0.12] |
Training under counter damage gives the best agent even when tested without it. Re-review: style unchanged (157 heavies
vs 1 light, 70 of ~106 hits mid-heavy), but hits taken fell 13.1 -> 9.8/min and time on the wall 7% -> 2%; human gap 0.45
(more rolls: 1.29 per strike). No learning across fights in any arm.
Root cause of heavy-only play: heavy posture damage was 4.2x a light's (38 x 70/40 vs 16) for 1.75x the damage, so heavies
feed posture breaks and ripostes. New v3 rule "poise": heavy posture ~2x a light's (ER-like).

### Dec 8: poise arms, trace review, roll-spam stall found and fixed
- Poise rule (heavy posture ~2x a light, as in ER) arms, 20M steps from h_counter. Instinct on 48 held-out bosses (poise rules): p_both 0.42, p_counter_s1 0.39, p_counter_s2 0.36, p_plain 0.36. Hybrid (reader+planner) partial (6 of 8 fights before a time limit): ~0.60 for p_both / p_counter arms. Full rerun with h_counter baseline on poise rules in progress.
- Trace review (16 bosses, instinct): play style changed as intended. Lights now outnumber heavies (p_both 1626 lights vs 1025 heavies; h_counter was 339 vs 1543), and hits taken fell from 16.7/min to 3.0/min.
- New cheese found: 7 of 16 p_both fights ended at the 300 s timer. The agent rolls continuously at 0 stamina for minutes, kiting at 7-9 m, and mashes heal with no flasks left. Two causes: (1) the stamina-regen delay counted from the start of a roll, so it expired during the roll and stamina refilled immediately; (2) the reward made a timeout (-6 - clock) slightly cheaper than dying (-6 - HP cost), so once a fight looked lost, stalling paid.
- Fix: the 0.5 s regen delay now counts from the end of a roll or attack (as in ER), so a zero-stamina roller gets a ~0.6 s vulnerable gap every cycle; a timeout now costs 10, more than dying. Fine-tuning 4 arms (10M steps) on the fixed rules.
- Instinct CIs on poise rules (48 bosses x 8 fights, paired vs h_counter evaluated on the same rules, 0.26 [0.18, 0.34]): p_both 0.42 (+0.17 [0.10, 0.24]), p_counter_s1 0.39 (+0.14), p_counter_s2 0.36 (+0.10), p_plain 0.36 (+0.11). Training on ER-like poise recovers and exceeds the old win rate with lights-first play. The p_both teacher arm is best but is one seed. The hybrid reruns were lost to a container restart; those will be redone on the stamina-fixed rules after the fine-tune.

### Dec 8-9: checkpoint loss and rebuild
- Container resets (the session is reclaimed when idle) wiped every uncommitted results/souls_sim/*.pt. Checkpoints are now committed (git add -f) and copied to the project folder.
- Rebuild on current rules (poise, stamina-delay fix, timeout cost 10; p_both recipe: style 0.03, open_bc 0.5 + dodge_bc, anneal, COUNTER_X 1.25): r_d06 3.3M + r_d06b 25M at diff 0.6. Hybrid on 24 held-out bosses at diff 0.6: fight 1 0.42, fight 2 0.62.
- Fine-tuning straight to diff 0.8 stalled (train win ~2% after 10M steps), as before; now training a 0.7 step (r_d07).
- Videos: final-project/videos/sim_v6_win.mp4 (boss 1002001, 2/2 wins at 0.6), sim_v6_loss.mp4 (boss 1002002).
- Review notes from the videos: it punishes recoveries (with heavies, which are now ER-valued), but sometimes backs off during an opening, and it uses its flasks early (0 flasks by 20 s in one fight).

### Dec 9: "it didn't dodge anything" (Aryan, on sim_v6_win.mp4)
- Swing audit (24 held-out bosses, diff 0.6, r_d06b): of boss swings that reach the active frames, hybrid gets hit 0.89, rolls through 0.04, blocks 0.07. It wins by trading: heavy attacks into wind-ups and flasks to out-heal.
- A dodge is feasible: the privileged perfect-timing roller (dodge teacher alone, no attacks) rolls through 0.92 of swings (0.03 hit). Ablating catch/lat/chase barely changes that; 'ai' (reach-aware combos) lowers it to 0.75.
- Why trading wins: a boss hit is ~17 of 100 HP and 4 flasks restore 45 each, so it takes ~16 hits to die (ER bosses kill in 3-5). The clock reward also prices a hit at only 0.04/HP. Fix under test: balance rule with BAL_X=2 (~34 per hit), from r_d07c at diff 0.7: dg_teach (open+dodge teacher, no anneal) vs dg_plain.
- Video bug: render.py's default agent used net.search with an untrained world model (wm 0), so the filmed actions and "PLAN" HUD were not the evaluated hybrid agent. Use --agent reader from now on.
- Replay fixes (cosmetic): roll animation now follows the roll direction (it always played a forward roll), boss walk/run cycles follow its ground speed (it skated while chasing), and the knight is kept 1.7 m from the 2x boss model so it no longer clips into its legs.
- Result (30M steps each, BAL_X=2, diff 0.7, from r_d07c): both arms collapse to 0-2% held-out wins. Swing audit (instinct, 24 bosses): dg_teach now rolls through 0.26 of swings (from 0.04), hit 0.50, whiff 0.16, but mashes roll (1855 roll presses in 24 fights) and rarely attacks. dg_plain turtles behind its guard instead (blocked 0.83, rolled 0.00), another un-human answer to high damage. The jump was too big. Next: diff 0.6 from r_d06b with a constant dodge teacher at BAL_X 1.5 and 2.0 (dh_15, dh_20).
- dh arms (diff 0.6, constant dodge teacher, 20M): BAL_X 1.5 -> instinct rolls through 0.14 of swings, hit 0.72, 2/24 wins; BAL_X 2 -> 0.10, 0/24. Still mostly trading.
- Perception check (r_d06b): the aux head's time-to-hit estimate has MAE 8 frames (corr 0.63) against a dodge window of ~9 frames, so a reflex on it never fires usefully. The agent cannot time a roll from its own perception yet.
- Planner-side fixes (r_d06b, 24 bosses, diff 0.6): always adding side/back rolls to the search candidates and pricing HP in the search (HPW 0.3) -> rolled 0.04 -> 0.23, hit 0.89 -> 0.64. Adding no-trade (no attack starts while its own aux head sees a wind-up) -> rolled 0.23, hit 0.55, blocked 0.12. Wins flat (12-15 of 24).
- Where the remaining hits land (hybrid_dc): 55% mid-heavy (a 1.6 s heavy started before the boss's wind-up), 15% while drinking, 14% inside a mistimed roll.
- Next: train with a dodge bonus (DODGE_R 0.5 per swing rolled through) and an extra hit price (HIT_W 0.05), constant teacher, base damage vs BAL_X 1.5 (dr_base, dr_b15).
- dr_base (DODGE_R 0.5, HIT_W 0.05, constant teacher, base damage, 20M from r_d06b): training held-out 0.46 at diff 0.6. Swing audit, instinct: rolled 0.11 (r_d06b 0.04), hit 0.82; 180 of 259 hits land mid-heavy.
- Boss timing is not visible to perception alone: the pose shows wind-up progress as a fraction, and a delayed swing holds a still pose, so time-to-hit depends on per-boss wind/hold lengths. That is exactly what the reader learns. Reader reflex ('rr'): roll when the reader's wind length + earliest observed release says the hit lands 8-14 frames out.
- dr_base, hybrid + dodge candidates + no-trade + reader reflex: rolled 0.27, hit 0.50, whiff 0.11, wins 14/24 (vs 9-11 without). Banning heavies outside perceived recoveries pushes hits to 0.39 and rolls to 0.32, but wins drop to 7/24 (the policy was never trained that way).
- render.py --dodge films the 0.27/0.50 setting.
- Filmed setting (render --dodge): hybrid + no-trade + no-drink-into-a-swing + reader reflex, without forced roll candidates (those caused roll mashing: 6442 presses vs 2713). Audit: rolled 0.23, hit 0.55, blocked 0.16, wins 15/24. Replay camera now sits 35 degrees off the lock-on line so rolls read against the boss. Videos: final-project/videos/sim_v7_dodge_A.mp4 (boss 1002001, 2/2), sim_v7_dodge_B.mp4 (boss 1002006, 2/2).
- Counter-hit arms (counterhit on: x COUNTER_X damage when hit mid-attack, as in ER; DODGE_R 0.5, HIT_W 0.05, teacher; 20M from dr_base, diff 0.6). Audit with the filmed setting (24 bosses):
  dr_base (COUNTER_X 1.5 test): hit 0.57, rolled 0.24, blocked 0.12, 94 hits mid-heavy, wins 11.
  dc_c15: hit 0.54, rolled 0.22, blocked 0.19, 77 mid-heavy, wins 12.
  dc_c20: hit 0.19, rolled 0.25, whiff 0.50, only 19 mid-heavy, wins 12; fights ~3x longer (~130 s), ~4 hits taken/min (was ~12; human 1.8). Checking whether the length is spacing or stalling (timeouts).
  dc_c20 rerun: 10 wins, 2 timeouts of 24, so the long fights are mostly real fights (~2-3 min, ER-like length), not stalling. Video review (final-project/videos/sim_v8_careful_win.mp4, boss 1002006, 190 s win): it rolls away from swings and keeps spacing, but often walks back during the boss's recovery instead of punishing, and it mashes roll (28% of decisions). Next: make it take its openings.
- Openings (from dc_c20, 20M, COUNTER_X 2, open_bc 1.0 constant): punish rate = hits dealt during a boss recovery or break / recoveries (all recoveries, incl. mid-combo). dc_c20 0.16 (13 wins), op_bc 0.12 (8 wins, longer fights, whiff 0.57), op_bc_rc (+ROLL_C 0.02) 0.17 (11 wins) with roll presses halved (3595 vs 7562) and shorter fights. A stronger opening teacher alone does not make it punish: it keeps 4+ m away (whiff 0.4-0.57), so most openings are out of its reach. The spacing itself needs to change.
- Punish shaping (from op_bc_rc, ROLL_C 0.02, --punish = reward per hit landed in a recovery/break + 0.3 per roll-dodge):
  pn_05: punish rate 0.18, rolled 0.25, hit 0.27, whiff 0.42, 13 wins.
  pn_15: punish rate 0.31 (from 0.17), rolled 0.33, hit 0.32, whiff 0.25 (fights closer), 12 wins, 0 timeouts, ~84 s fights, ~7 hits taken/min. The most human-looking mix so far: dodge, then punish.
  Videos (pn_15, --dodge): final-project/videos/sim_v9_dodge_punish_A.mp4 (boss 1002006, 65 s win), sim_v9_dodge_punish_B.mp4 (boss 1002003, 114 s win). Review: lights during recoveries, waits out the boss's idle to recover stamina, rolls on wind-ups.
- pn_d07 (pn_15 recipe, 40M at diff 0.7): training held-out (instinct) flat at 3-5%. Filmed setting at diff 0.7 (24 bosses): pn_15 rolled 0.43, hit 0.26, punish 0.27, 6 wins; pn_d07 rolled 0.52, hit 0.26, punish 0.31, 8 wins, 0 timeouts. Dodging now dominates its defence (52% of swings rolled through), but at 0.7 it wins only a third of first fights.

### Dec 9: architecture review -> reader-conditioned policy (READ_OBS)
- Review write-up: Claude Doc "SoulsSim architecture review and final-model plan" (https://claude.ai/artifact/EjHoNj2xvPLoqnb6oCSE1X).
- Change: the sim keeps an internal BossReader (READ_OBS=1) and appends 7 features about the coming move to the observation: seen?, count, read wind-up length, earliest/latest delayed release, frames into the segment, implied time-to-hit. The reader persists across fights of the same boss in evaluation (keep_reader). Cost: ~12% sim speed. Planner root no-trade now uses the agent's perceived wind-up (no privileged state).
- A/B, 30M steps at diff 0.7 from pn_d07, same seed and recipe (counter x2, HIT_W 0.05, DODGE_R 0.5, ROLL_C 0.02, punish 1.5, teachers):
  training: read 0.09 train win / 0.58 dmg vs base 0.06 / 0.52.
  48 held-out bosses, diff 0.7, one fight each:
  instinct: read rolled 0.45, hit 0.39, 6 wins; base rolled 0.38, hit 0.40, 4 wins.
  hybrid: read (no hand reflex) rolled 0.46, hit 0.30, punish 0.34, 21 wins; base WITH the hand reflex rolled 0.45, hit 0.29, 12 wins.
  The reader-conditioned policy matches the hand-written dodge reflex on dodging without it, and wins 21 vs 12 of 48 with the planner. Hits taken mid-heavy: 0 (base hybrid 4; was 94 in dr_base).

### Dec 9: course-methods audit (Aryan: use the Cognitive AI course fully)
- Mapping table added to the review doc (https://claude.ai/artifact/EjHoNj2xvPLoqnb6oCSE1X).
- Bug found by the audit: the reader marks a move "seen" on its first frame, so on a move's first appearance the reader features (and the planner's imagined boss) used a wind-up length of 0-1 frames. "Known" now means a completed wind-up was observed (sim.read_feats and reader.apply).
- Folded in Griffiths & Tenenbaum (2006) optimal prediction: READ_BAYES=1 adds E[time to hit | time elapsed] and its SD, from a population prior over boss timings (4096 bosses at the current difficulty; the overhypothesis) sharpened by this boss's read timings. Accuracy vs true time-to-hit (random play, diff 0.7): read moves MAE 1.4 frames, unseen moves 8.5 (old read feature 1.9 / 20.3; the policy's own aux estimate ~8).

## Dec 10: final model evaluation (48 held-out bosses x 8 fights, diff 0.8)

Env: `READ_OBS=1 [READ_BAYES=1 for final_b] V3_OFF=balance,longfight COUNTER_X=2.0`, `scripts/souls_reader_eval.py --rules v3 --diff 0.8 --n 48 --fights 8 --particles 4`, bootstrap CIs from `scripts/souls_stats.py` (dumps `results/souls_sim/eval_final_*.json`).

| Model | Mode | Win (95% CI) | Fight 1 | Fight 8 | Never won | Median deaths to first win |
|---|---|---|---|---|---|---|
| final_b (reader obs + Bayesian timing prior) | instinct | 0.64 (0.53-0.74) | 0.60 | 0.60 | 15% | 0 |
| final_b | reader+planner (hybrid) | **0.71 (0.61-0.81)** | 0.73 | 0.65 | 8% | 0 |
| final_a (reader obs, no Bayes) | instinct | 0.03 (0.02-0.06) | 0.00 | 0.06 | 77% | 8 |
| final_a | hybrid | 0.22 (0.15-0.31) | 0.21 | 0.19 | 42% | 3 |

- Bayesian optimal-prediction inputs (E[tta|elapsed], SD; Griffiths & Tenenbaum) are the decisive change: instinct +0.60 (paired CI 0.50-0.70) over final_a with the same rules, reward and steps (plus the auto curriculum).
- Planner on top of final_b adds +0.07 (paired CI -0.02 to +0.16): the policy now carries most of what the planner used to supply.
- Deterministic (argmax) eval wins far more than the stochastic training rollouts (held-out 0.36 at training end).
- No cross-fight improvement: final_b is strong on fight 1 and hybrid drifts down slightly late (late-minus-early -0.08). Within-fight reading does the work; cross-fight memory is still an open item.

### final_b play-style audits (diff 0.8, 48 bosses)

Swing audit (`scripts/souls_swings.py`): per boss swing, instinct hit 0.18 / rolled 0.70 / blocked 0.09; hybrid hit 0.17 / rolled 0.73 / blocked 0.07. Earlier (Dec 9) the agent rolled 4% and was hit 89%: dodging is now real. Punish rate 0.32-0.34, no timeouts.

Human gap vs ER footage (`souls_sim/audit.py` + `scripts/human_gap.py` features): instinct 0.77, hybrid 0.90 (v5 was 0.35). Roll timing is human (roll lead 0.27-0.30 s vs 0.30 s), but it over-rolls (0.87 rolls per strike vs 0.49) and under-punishes (0.06-0.12 attacks per opening vs 0.61, 88-94% of openings left unused, punish delay 0.13 s vs 1.0 s). 61-66% of its damage lands while the boss is still in a strike. So it is a very safe dodger that chips in during long strikes, not a human punisher.
Next: final_c fine-tune from final_b with --punish 3.0, ROLL_C 0.05, style 0.05, auto curriculum 0.8 -> 1.0.

final_c attempt 1 (punish 3, ROLL_C 0.05, auto curriculum thr 0.35 -> 1.0): the strong init passed the threshold at once, diff jumped to 0.9 by 2M steps and held-out win collapsed 0.38 -> 0.12 (dmg 0.74 -> 0.53) by 6.5M; the container restart then stopped it. Aborted (results/souls_sim/aborted/). Restarting at fixed diff 0.8 so the punish change is not confounded with difficulty.

### final_c (punish 3.0, ROLL_C 0.05, style 0.05, fixed diff 0.8, 16M steps from final_b): rejected

48 bosses x 8 fights, instinct: 0.555 (per fight 0.44 -> 0.54) vs final_b 0.638. Swing audit: hit 0.18 / rolled 0.72 / blocked 0.08 (same as final_b). Human gap 0.82 (final_b 0.77); attacks per opening 0.10 (final_b 0.12). Stronger punish shaping did not make it punish more. **final_b is frozen as the paper / presentation model.**

Presentation deck: https://claude.ai/artifact/Kt9qYTVSXP7s8cyqSGfZMX . Paper draft (Claude Doc): https://claude.ai/artifact/Rj3vvf99gtRZ5LRzZ3HT2R . Videos: final-project/videos/sim_final_b_{1002001,1002003,1002006}.mp4.

## Dec 10 (night): test-time ablations, LLM coach, headline correction
- Test-time input ablations of frozen final_b (instinct, 48 bosses x fights 1-4, base 0.63 [0.52,0.73]):
  Bayes zeroed 0.635; Bayes only for read moves 0.625; noise on Bayes tta SD 2/4/8/16 frames 0.66/0.58/0.60/0.61 (all n.s.);
  Bayes set to prior for read moves 0.24; reader countdown (tta feature) zeroed 0.005; reader zeroed 0.00; prior only (reader zeroed) 0.005.
  => the policy depends entirely on the reader's countdown; the Bayes channel is redundant (used only as a confidence flag).
  The final_a -> final_b gain (0.03 -> 0.64) was training (+40M steps, curriculum), not the Bayes input. Matched control final_m running.
- Per-boss: win rate vs mean wind-up Spearman 0.67 (p=2e-7), min wind-up 0.55; only these survive Holm. Bosses with mean wind-up <0.8 s: 30% vs 74%.
- LLM coach (Claude Sonnet 5.5 via claude -p; knobs plan_moves/no_attack_moves/punish_bias/heal_below), hybrid, 48 x 4 fights:
  none .65/.73/.69/.71, rule .77/.73/.65/.71, llm .73/.67/.69/.75. Fights 2-4 vs none: llm -0.007 [-0.11,0.10] p=1.0; rule -0.014 p=0.90. No help.
  Advice was specific and sensible (144/144 valid); knobs have little leverage over reflexes.
- Planner sampling is unseeded: fight-1 hybrid ranged 0.65-0.77 across identical runs.

## Dec 10 early: matched control, why no learning across deaths, rehearsal

- Matched control final_m (Stage B recipe without READ_BAYES, 33.4M of 40M steps, job limit): instinct 0.565 [0.456, 0.669]. final_b - final_m = +0.073 [0.010, 0.135], permutation p = 0.035, Wilcoxon p = 0.024. Training explains +0.53 of the +0.60 Stage A->B gain.
- Reader saturation (`scripts/souls_read_saturation.py`): the reader keeps its posterior across fights (keep_reader), but 88.9% of boss swings in fight 1, 99.8% in fight 2 and 100% in fight 3 come from moves already read. Nothing is left to infer after fight 1.
- Rehearsal between deaths (`scripts/souls_rehearsal_eval.py`, stats `paper/reh_analysis.py`): after each fight, 15 PPO iterations (~0.7M steps, ~10 imagined fights per boss, lr 1e-4, one policy shared by the 48 bosses) on bosses sampled from the reader (read moves exact, unread from prior). Fights 2-8: no update 0.643; rehearse 0.649 (+0.006 [-0.065, 0.080], p = 0.94); generic random-boss practice 0.670 (+0.027 [-0.045, 0.101], p = 0.54); rehearse - generic -0.021 (p = 0.54). Null.

## Dec 10 morning: cross-death learning, round 1 (fine-tunes from final_b, 20M steps, lr 3e-4, seed 131)

- xd1: OUT_OBS=1 (outcome memory per boss move: hits taken, rolled, hit while attacking; fight index; last result) + REPEAT_FIGHTS=4 + --keep_h (GRU state kept across deaths). cont1: same fine-tune without any of it.
- 48 bosses x 8 fights, instinct: xd1 0.518 (per fight .50 .44 .50 .50 .58 .54 .58 .50), cont1 0.505 (.50 .56 .44 .48 .56 .50 .52 .48); final_b 0.638.
- Both fine-tunes lose ~0.12-0.13 vs final_b (CIs exclude 0): continuing training at lr 3e-4 with a fresh optimizer degrades the frozen model (as with the earlier punish fine-tune and curriculum restart).
- Cross-fight slope: xd1 +0.011/fight [-0.007, 0.029], cont1 -0.001; paired difference +0.012 (p = 0.17). Late-minus-early: +0.07 vs +0.02. Directionally the first sign of cross-death improvement; not significant. xd1 training win rate 0.43 vs 0.34 (memory helps on repeated bosses during training).
- Round 2: same pair at lr 1e-4, 18M steps (xd2, cont2).

## Dec 10 morning: cross-death round 2 (lr 1e-4, 18M steps, seed 141)

- xd2 (OUT_OBS + REPEAT_FIGHTS=4 + keep_h): 0.599 (per fight .58 .58 .65 .62 .69 .56 .58 .52), slope -0.007/fight [-0.026, 0.010]. cont2 (plain): 0.570, slope +0.005. xd2 - cont2: +0.03 (p = 0.37), slope diff -0.013 (p = 0.36). Lower lr halves the fine-tune damage (-0.04/-0.07 vs final_b, n.s.).
- Conclusion: RL^2-style memory + outcome features do not yield cross-death improvement at this budget; round 1's +0.012 slope was noise.
- Next: headroom test (scripts/souls_rehearsal_eval.py --arm oracle: PPO between fights against the TRUE boss, same budget as rehearsal) and fast-boss practice (FAST_FRAC=0.3, fast1).

## Dec 10 late morning: headroom and fast-boss practice

- Oracle practice (PPO between fights against the TRUE bosses, same budget as rehearsal, shared policy): 0.674 (per fight .60 .75 .77 .67 .62 .67 .69 .62), +0.036 vs no update (p = 0.35). Fights 2-3 jump to 0.75-0.77, then drift back: early updates help, continued shared-weight updates drift. Fast bosses (mean wind-up < 0.8 s, n = 11): 0.43 vs 0.30 no update; rehearsal (imagined boss) 0.39.
- Fast-boss practice (FAST_FRAC=0.3, 30% of training bosses with 0.7x wind-ups, 18M steps, lr 1e-4): 0.549 overall, fast bosses 0.22; vs cont2 -0.02 (p = 0.57). No help: practising on faster random bosses does not transfer.
- Next: per-boss adapter (--adapter): network frozen, PPO learns only a per-boss logit bias indexed by the boss's current move (48 x 7 x 54), i.e. a boss-specific strategy that cannot drift the shared policy. Arms: oracle and rehearse.

## Dec 10 midday: per-boss strategy adapter (network frozen; PPO learns a 48 x 7 x 54 logit bias by boss and boss move)

- Practice against the TRUE boss (oracle, --adapter): 0.701, per fight .60 .62 .73 .77 .69 .73 .71 .75; slope +0.016/fight [0.004, 0.030] (first CI above 0 in this project); fights 2-8 vs no update +0.071 [0.006, 0.146], permutation p = 0.06.
- Practice against bosses imagined from the reader (rehearse, --adapter): 0.674, .60 .69 .73 .69 .71 .67 .67 .65; slope 0.000; fights 2-8 +0.042 [-0.018, 0.110], p = 0.25.
- Compared with updating the whole network (reh_oracle +0.042, reh_rehearse +0.006), the boss-specific adapter learns more and does not drift.
- Reading: real cross-death improvement exists when the practice model is the true boss; the reader's model (timings only, prior for behaviour and stats) closes about half of it. Model-gap test running: rehearse + true behaviour params (walk, think, pref, read) and rehearse + true stats (dmg, hp, stance).
- Model-gap test (rehearse + adapter, with some boss parameters copied from the truth): behaviour (walk, think, pref, read) 0.659, slope +0.008; stats (dmg, hp, stance) 0.635, slope -0.002. Neither beats plain rehearse (0.674); differences are within noise (p = 0.65, 0.12). The oracle-vs-rehearse gap is not explained by these parameter groups and may be partly noise: replicating with sim seed 12 (oracle, rehearse, none).
- Replication, sim seed 12: adapter+oracle .56 .62 .62 .71 .69 .71 .69 .69 (0.661); adapter+rehearse 0.661; no update 0.651 (.56 .65 .67 .67 .65 .77 .60 .65). Fights 2-8 vs no update: oracle +0.012, rehearse +0.012 (n.s.).
  Pooled over the two seeds (per boss): oracle +0.042 [0.003, 0.082] (p = 0.06), rehearse +0.027 [-0.016, 0.071] (p = 0.27), oracle - rehearse +0.015 (p = 0.49); slope vs no update +0.010 (p = 0.17) and 0.000.
  CORRECTION: the seed-11 "learning curve" was mostly noise (no-update curves also wander by +-0.1 per fight). The adapter gives at most a small late gain; oracle ~ rehearse.
- One fight per boss per index is too noisy for slopes. New eval: --erep 4 (4 independent envs per boss, adapter shared per boss), seed 21: none / adapter+oracle / adapter+rehearse.

## Dec 10 afternoon: high-power eval (48 bosses x 4 independent runs, seed 21) -- learning across deaths EXISTS (one-shot)

- No update, reader kept: .48 .62 .66 .62 .66 .64 .64 .70 (0.625). Reader RESET before every fight: .48 .52 .55 .56 .55 .51 .55 .56 (0.534).
  Fights 2-8, kept - reset: +0.104 [0.068, 0.141], p < 1e-4. Seed 22 (kept): .55 .64 .68 .62 .62 .65 .62 .62; jump f1 -> f2-8 +0.09 (p = 0.02).
  Slope within fights 2-8 (kept): +0.007 (p = 0.10). So: one-shot improvement after the first death via the carried posterior, then a plateau (posterior exhausted, 99.8% of fight-2 swings read).
  The old 1-run eval (final_b fight 1 0.60 = fight 8 0.60) hid this by noise.
- Adapter (per-boss logit bias, network frozen) on top, fights 2-8 vs no update: rehearse imagined boss +0.041 [0.010, 0.075] (p = 0.02); true boss +0.071 [0.041, 0.102] (p < 1e-3); oracle - rehearse +0.03 (p = 0.15).
- Paper (sec. Learning across deaths, Fig. deaths) and deck slide 15 updated; paper/deaths_fig.py builds the figure.

## Dec 13: why fast bosses win (scripts/souls_fast_audit.py, final_b instinct, 48 bosses x 2 runs x 2 fights)
- Fast bosses (mean wind-up < 0.8 s, 11/48): win 0.30 vs 0.71; agent lands 14.0 hits/min on both, takes 5.5 vs 3.6 hits/min. 63% vs 27% of swings have wind-up < 0.7 s.
- P(hit | free at wind-up start): 0.10 (short) vs 0.09 (long) -> reaction to a read swing is NOT the bottleneck. P(hit | attacking at start): 0.57 vs 0.18; healing 0.48 vs 0.27. Commitment explains ~1/3 of excess hits; more hits from free starts on fast bosses (0.13 vs 0.09) another ~1/3 (unexplained by per-swing wind-up).
- Test-time latency (LAT_EXEC, obs unchanged): 0.2 s (trained) 0.633, 0.1 s 0.129, 0 s 0.000 -> the policy is calibrated to its own lag; latency can only be tested by retraining.
- Commitment gate (attacks masked unless boss recovering/broken/>6 m): 0 hits dealt in 192 fights. Heal gate: slow 0.20, fast 0.00.
- Paper updated (error analysis + Appendix "Why fast bosses win"). Training-seed replicate final_b2 (Stage B recipe, seed 122) started.

## Dec 15: reviewer checks before submission
- Seed-2 learning across deaths (erep 4, seed 21): reader kept vs reset fights 2-8 +0.045 [0.015, 0.078] p=0.006 (seed 1 +0.104); pooled +0.075 p<1e-4. Kept f2-8 minus f1 pooled +0.11.
- 1-run evals, fight 1 vs 2-8 pooled over seeds: instinct +0.07 (p=0.12), hybrid -0.07 (p=0.14). Planner gain pooled +0.081 (p=0.06); fights 1-3 +0.188 (p<1e-4), fights 4-8 +0.017 (p=0.76) (post-hoc split).
- Equal-steps check (training curves, held-out win 28-33.4M): M 0.33, B 0.31, B' 0.24.
- Two-seed means: hybrid 0.66 [0.57, 0.75], instinct 0.58 [0.48, 0.68]. Paper leads with these.
