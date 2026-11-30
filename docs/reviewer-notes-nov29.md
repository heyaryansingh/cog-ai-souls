# Reviewer notes (hourly repo watch, Nov 28-29), passed on by the coordinator
Steering suggestions; the later note wins on conflicts. Priority set by Aryan: LLM critic + human-like play first.
1. B84: unconfound (2x2 active-frame gating x 0.8 staff timing on Margit; MARGIT_CAL=2/CAL1 vs B81), v2.1 on Godrick passive+reactive, one frozen sim. Stop tuning the sim to the moves that killed the agent; measure moves blind from footage or fit timings as a posterior (BayesSim); per-move windows and hit counts from footage. Count episodes with no commit (act_peak=1e6). Rerun v6/PPO/perception-only under v2.1.
2. Godrick 31%->14% (n.s.): matched-seed 2x2 env v2/v2.1 x MIRROR_ACTWIN; annotate Godrick from the laptop videos; learn active windows as posteriors from hit/whiff contacts and sample them in imagination (PETS); report deaths-to-first-win.
3. B85 (Margit 69%): replicate on fresh pre-fixed seeds; resumable runs; calibrate Godrick per move; CVaR planning over the sampled active frame; power check before ToM H2 variants.
4. G6: damage dealt should depend on the boss's animation/phase (punish windows); learned V(myHP, bossHP) instead of hand-set k; RHEA with opponent modelling baseline (Tang et al. 2020); freeze boss v3 by hash; deaths-to-first-win.
5. G10/G11: per-seed or logistic mixed model (win ~ fight index, random slope per seed) on 6+ seeds; detect onset from pose velocity; feints; Thompson single-sample planning vs K=8; expert on the same seeds x100 for a CI.
6. G12/G13: blending is the headline: key the hit table on the previous move or on swing phase from weapon motion; recogniser over-splits ~3x (sticky HDP-HMM / BP-AR-HMM); phase-functioned hit timing.
7. G13c: thr 0.12 was chosen with labels: pick it label-free (held-out predictive log-lik or DP-means) and freeze; TOST with a smallest effect of interest, or fights-to-first-win / mixed-model slope.
8. G13d: don't headline pooled p=.04 (only seeds 10-12 clean, p~.11): per-seed paired differences, mixed model, stratified bootstrap (rliable); keep script_bot ACTIVE windows and the a0min clamp out of the honest arm.
9. G14: Duelist was retuned after results, so not held out: freeze v4 as a dev boss, spec boss 5 before running it; restore delays as an arm; no within-run learning yet; transfer as fresh vs pretrained on the same seeds with jumpstart, AUC, asymptote; retune the expert on v4 or get a human baseline.

## Reviewer notes, Nov 30 16:10 (via coordinator; suggestions)
- H2/H3: rerun G6 and G13d on a frozen boss (v3 had 3 harmless moves). piKL prior and H3 gap use the same 5 clips:
  fit on Margit, score on Godrick, then swap. Bootstrap CIs on the gap; hand-label ~20 sheets. Footage shows only wins:
  add deaths or state the limit.
- H4-H6: realistic reads: Elden Ring delays are fixed animation variants; input reads are move choices triggered by the
  player's action. Give boss 6 fixed delay variants + action-triggered choices. Show boss 6 is winnable (whole-fight
  rollback oracle) or fix the boss. 5+ seeds, seed-clustered CIs, report damage taken. research-log stops Nov 25.
- H6 v2 didn't replicate: lock thresholds before testing; add a no-read control.
- H7: test at seed level (n=6). Control that drops rolls at random, matched to rolls per strike. Held-out boss 7 that
  punishes late rolls (delayed second swing). Merge H6/H7. Learn the cutoff per boss (Thompson / Bayesian Policy Reuse
  over 0.3-0.6 s, footage 0.3 s prior); win if it keeps 40.5% on boss 6, 30/30 on v3, adapts on boss 7. Report deaths to
  first win. v3 only as a no-regression check.
- Ambitious: "does this boss read me?" as a hidden belief updated after each caught roll (I-POMDP).
