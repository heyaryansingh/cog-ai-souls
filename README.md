# Reading the Boss: SoulsSim

**Final project (Cognitive AI, December 2026). The final work is on the `research` branch, which is this branch.**

An agent that explicitly infers each boss's move timing within a fight (a boss reader plus a Bayesian
time-to-hit predictor) and gives that estimate to a small recurrent PPO policy and a sampling planner.
It beats procedurally generated souls-like bosses it never saw in training.

- **Paper (NeurIPS 2026 format):** [`paper/main.pdf`](paper/main.pdf). LaTeX source: `paper/main.tex`, `paper/results_macros.tex`, `paper/refs.bib`, `paper/figs/`.
- **Final checkpoint:** [`results/souls_sim/final_b.pt`](results/souls_sim/final_b.pt) (Stage B, seed 121; all headline numbers).
  Also: `final_b2.pt` (Stage B, second seed), `final_m.pt` (matched control, no Bayesian input), `final_a.pt` (Stage A).
- **Video:** [`videos/sim_final_b_1002006.mp4`](videos/sim_final_b_1002006.mp4), the final agent beating an unseen boss (SoulsSim state replayed in Godot).
- **Talk slides:** `paper/talk/SoulsSim_talk.pptx` (built by `paper/talk/make_deck.py`).
- **Research log:** `docs/engine-comparison.md` (every run, in order; the SoulsSim work starts at "Dec 5").

## Headline results (48 held-out bosses × 8 fights, difficulty 0.8)

| Agent | Seed 1 (`final_b`) | Seed 2 (`final_b2`) | Mean |
|---|---|---|---|
| Policy + planner (hybrid) | 0.71 | 0.61 | 0.66 |
| Policy alone (instinct) | 0.64 | 0.52 | 0.58 |
| Matched control, no Bayesian input (instinct) | 0.57 | | |
| Stage A (instinct) | 0.03 | | |

Deleting the reader's countdown input drops wins to 0.005 (seed 1) and 0.00 (seed 2); deleting the Bayesian input changes nothing.

## Setup

```bash
pip install torch numpy scipy matplotlib     # CPU is enough; Python 3.10+
export PYTHONPATH=.
# environment flags used by every final run (rules v3, reader + Bayesian inputs)
export READ_OBS=1 READ_BAYES=1 V3_OFF=balance,longfight COUNTER_X=2.0
```

## Run

```bash
# Evaluate the final agent: 48 unseen bosses x 8 fights (instinct = policy alone, hybrid = + planner)
python scripts/souls_reader_eval.py --mode instinct --rules v3 --diff 0.8 --n 48 --fights 8 --ckpt results/souls_sim/final_b.pt --dump out.json
python scripts/souls_reader_eval.py --mode hybrid   --rules v3 --diff 0.8 --n 48 --fights 8 --particles 4 --ckpt results/souls_sim/final_b.pt

# Quick smoke test (about a minute)
python scripts/souls_reader_eval.py --mode instinct --rules v3 --diff 0.8 --n 4 --fights 1 --ckpt results/souls_sim/final_b.pt

# Test-time input ablations (BAYES_ABL = zero | readonly | prior | noise16 | reader_tta_zero | reader_zero | all_zero)
BAYES_ABL=reader_tta_zero python scripts/souls_reader_eval.py --mode instinct --rules v3 --diff 0.8 --n 48 --fights 4 --ckpt results/souls_sim/final_b.pt

# Learning across deaths: reader kept vs reset, 4 runs per boss; per-boss adapter between deaths
python scripts/souls_rehearsal_eval.py --arm none --erep 4 --seed 21
python scripts/souls_rehearsal_eval.py --arm none --erep 4 --seed 21 --reset_reader
python scripts/souls_rehearsal_eval.py --arm rehearse --adapter --erep 4 --reps 4 --seed 21

# Error analyses: per-swing audit of fast bosses; swing outcomes; reader saturation
python scripts/souls_fast_audit.py
python scripts/souls_swings.py results/souls_sim/final_b.pt instinct 48 0.8
python scripts/souls_read_saturation.py

# LLM coach between deaths (needs the `claude` CLI; --coach none | rule | llm)
python scripts/souls_llm_coach.py --coach rule --n 48 --fights 4

# Train Stage B from Stage A (about 2 h on 4 CPU threads); Stage A: same without --init and READ_BAYES
python -m souls_sim.planner --rules v3 --wm 0 --aux 1 --threads 4 --style 0.03 --diff 0.7 --auto_diff 0.8 --auto_thr 0.25 \
  --init results/souls_sim/final_a.pt --steps 40000000 --dodge_bc --open_bc 1.0 --punish 1.5 --seed 121 \
  --out results/souls_sim/final_b.pt --log results/souls_sim/final_b.jsonl

# Paper figures and PDF
python paper/make_figs.py && python paper/deaths_fig.py
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Code map

| Path | What it is |
|---|---|
| `souls_sim/sim.py` | SoulsSim: batched PyTorch simulator (30 Hz physics, 10 Hz decisions, 54 actions, procedural bosses, rules v3) |
| `souls_sim/reader.py` | Boss reader: per-move wind-up and hold statistics, the countdown to the hit |
| `souls_sim/planner.py` | Policy network (MLP encoder, GRU, heads), PPO training loop, and `sim_search` (the sampling planner) |
| `souls_sim/render.py` | Replays recorded fights in the Godot arena (`godot_arena2/`) for video |
| `scripts/souls_*.py` | Evaluations and analyses used in the paper |
| `paper/` | Paper source, figure scripts, statistics scripts, talk deck |
| `results/souls_sim/` | Checkpoints (`*.pt`), training logs (`*.jsonl`), evaluation dumps (`eval_*.json`) |

Earlier stages of the project (1D MiniSouls in `rtb/`, Godot arenas, other engines) are kept for reference;
their old README is `docs/README_minisouls_nov25.md`. No commercial game was run.
