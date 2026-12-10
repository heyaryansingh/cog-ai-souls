# Souls presentation package

Everything for the final-model slides and write-up. Run from the repo root with `export PYTHONPATH=$PWD`.

| File | What it does |
|---|---|
| `FINAL_MODEL.md` | Frozen config of `final_b`: checkpoint, env vars, eval command, architecture, training recipe, scripted vs learned |
| `record_fights.py` | Replays the exact eval loop (network alone, argmax, seed 11, reader kept) and records every frame to an npz |
| `render_2d.py` | Renders recorded fights to top-down mp4 videos and still sheets |
| `make_figures.py` | Builds the five results figures (95% bootstrap CIs over bosses) from saved eval files |
| `results/` | Eval outputs from this review: fresh bosses, perception tests, audit reconciliation, fine-tunes |
| `tex/` | LaTeX sources: `souls_final.tex` (write-up), `slides.tex` (beamer), `arch.tex`, `pipeline.tex` (TikZ diagrams) |
| `figures/` | Figure PDFs and PNGs |

Perception-test knobs added to `souls_sim/sim.py` (defaults leave behaviour unchanged): `PERC_LAG`, `PERC_SD`,
`MOVE_ERR`, `READ_ZERO`, `BAYES_ZERO`.

Build: `cd presentation/tex && latexmk -pdf souls_final.tex slides.tex` (needs `mathpazo`, TikZ, tcolorbox).
Videos: `READ_OBS=1 READ_BAYES=1 V3_OFF=balance,longfight COUNTER_X=2.0 python presentation/record_fights.py --ckpt results/souls_sim/final_b.pt --out rec.npz`, then `python presentation/render_2d.py rec.npz --env 0 --fight 0 --out A.mp4 --still A_stills.png`.
