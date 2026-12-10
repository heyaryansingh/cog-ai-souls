# Learning across deaths: what to say (Dec 10)

## Checked
- Research run (commit 23facf5 on research, Dec 10): final_b, 48 bosses x 4 independent runs, seed 21, network frozen.
  Move memory kept: 0.48 in fight 1, 0.62-0.70 in fights 2-8 (mean of 2-8 about 0.65). Memory wiped before each fight: about 0.53.
  Kept minus wiped, fights 2-8: +0.10 (0.07 to 0.14). Seed 22 repeats only the kept arm (+0.09 jump). Flat after fight 2.
  The simulator gives the reader each move's identity and fixed timing, so one sighting pins a move.
  Practice between deaths (per-boss adapter): +0.04 against imagined bosses, +0.07 against the true boss (upper bound).
- Same test here on final_c (the package's final model), 0.1 s delay, 48 fresh bosses x 4 runs (seeds 21-24):
  fight 1 0.77; fights 2-4 0.80 kept, 0.76 wiped; kept minus wiped +0.047 (0.016 to 0.082); wiped shows no rise.
  Files: results/xfight/, xfight_stats.py; eval switch KEEP_READER=0.

## Slide 15, one sentence
After its first death the agent wins about 10 points more often, but only because it remembers the timing of each
boss move it has seen: wipe that memory and the gain disappears, and the network itself never changes.

## Q&A
Q: So does it learn from dying?
A: Once, and as memory, not strategy. The simulator tells it which move is coming and the timings never vary, so one
sighting is enough. After the second fight it plateaus, and practising between deaths adds only 4 to 7 points.

Q: Isn't the simulator just handing it the answer?
A: Partly. With 0.1 s of delay and timing noise added (final_c) the memory gain shrinks to about 5 points. A real game
would need recognising moves from the picture, which this project hasn't done yet.
