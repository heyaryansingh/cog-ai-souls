"""Research talk (.pptx, imports into Google Slides; animated GIF clips play in both). 15 main slides + appendix.
Run: python paper/talk/make_deck.py  (needs sfig/*.png from make_slide_figs.py, eqs/*.png, arch2/arch3.png; optional final_m.json)"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from PIL import Image

D = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(D, "SoulsSim_talk.pptx")
REH = {k: json.load(open(os.path.join(D, f"reh_{k}.json"))) for k in ("rehearse", "generic") if os.path.exists(os.path.join(D, f"reh_{k}.json"))} or None
FM = json.load(open(os.path.join(D, "final_m.json"))) if os.path.exists(os.path.join(D, "final_m.json")) else None
INK, MUT, LIGHT, VERM, BLUE, GREEN = (RGBColor.from_string(c) for c in ["222222", "666666", "D9D9D9", "D55E00", "0072B2", "009E73"])
p = Presentation(); p.slide_width, p.slide_height = Inches(13.333), Inches(7.5); BL = p.slide_layouts[6]
N = 22; SC = 1.6 / 400   # equation images: rendered at 400 dpi, shown at 1.6x 10 pt


def text(s, x, y, w, h, paras, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT, space=5, anchor=MSO_ANCHOR.TOP):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.02); tf.margin_top = tf.margin_bottom = Inches(0.02)
    for i, para in enumerate(paras if isinstance(paras, list) else [paras]):
        pa = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); pa.alignment = align; pa.space_after = Pt(space)
        for seg in (para if isinstance(para, list) else [para]):
            t, st = (seg, {}) if isinstance(seg, str) else seg
            r = pa.add_run(); r.text = t; f = r.font; f.name = "Arial"; f.size = Pt(st.get("size", size)); f.bold = st.get("bold", bold)
            f.italic = st.get("italic", False); f.color.rgb = st.get("color", color)
    return tb


def img(s, name, x, y, w=None, h=None):
    path = os.path.join(D, name); W_, H_ = Image.open(path).size
    if w and not h: h = w * H_ / W_
    if h and not w: w = h * W_ / H_
    s.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h)); return w, h


def eq(s, name, x, y, k=1.0):
    W_, H_ = Image.open(os.path.join(D, "eqs", name + ".png")).size; return img(s, f"eqs/{name}.png", x, y, w=W_ * SC * k)


def rule(s, x, y, w, color=LIGHT, hgt=0.012):
    r = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(hgt)); r.fill.solid(); r.fill.fore_color.rgb = color; r.line.fill.background()


CNT = [1]
def slide(title, n, foot=None, section=None):
    CNT[0] += 1; n = CNT[0]   # numbered automatically (the n argument is ignored)
    s = p.slides.add_slide(BL)
    if section: text(s, 0.6, 0.28, 8, 0.3, section.upper(), size=11, color=VERM, bold=True)
    text(s, 0.6, 0.5, 12.1, 0.75, title, size=26, bold=True, anchor=MSO_ANCHOR.BOTTOM)
    rule(s, 0.6, 1.3, 12.13)
    text(s, 11.7, 7.08, 1.03, 0.3, f"{n} / {N}", size=10, color=MUT, align=PP_ALIGN.RIGHT)
    if foot: text(s, 0.6, 7.08, 10.9, 0.3, foot, size=10, color=MUT)
    return s


def table(s, rows, x, y, w, h, size=12, bold_last=False, colw=None):
    tb = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h)).table
    if colw:
        for j, cw in enumerate(colw): tb.columns[j].width = Inches(cw)
    for i, r in enumerate(rows):
        for j, c in enumerate(r):
            cell = tb.cell(i, j); cell.text = c; cell.margin_top = cell.margin_bottom = Inches(0.03)
            for para in cell.text_frame.paragraphs:
                para.font.size = Pt(size); para.font.name = "Arial"; para.font.bold = i == 0 or (bold_last and i == len(rows) - 1); para.font.color.rgb = INK
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0xF2, 0xF2, 0xF2) if i == 0 else RGBColor(0xFF, 0xFF, 0xFF)
    return tb


def cap(s, x, y, w, t, size=12, color=MUT, align=PP_ALIGN.LEFT, h=0.5): return text(s, x, y, w, h, t, size=size, color=color, align=align)


def lab(s, x, y, t, color=INK): return text(s, x, y, 12, 0.32, t, size=13, bold=True, color=color)


def notes(s, t): s.notes_slide.notes_text_frame.text = t


B = lambda t, c=INK: (t, {"bold": True, "color": c})

if REH:
    _r, _g = REH["rehearse"], REH["generic"]
    REH_TXT = [[B("Rehearsal (imagined boss): "), f"fights 2–8 {_r['late']:.2f} vs. {_r['base_late']:.2f} without updates (Δ {_r['d']:+.2f} [{_r['ci'][0]:+.2f}, {_r['ci'][1]:+.2f}], p = {_r['p']:.2f})."],
               [B("Generic practice (random bosses): "), f"Δ {_g['d']:+.2f} [{_g['ci'][0]:+.2f}, {_g['ci'][1]:+.2f}], p = {_g['p']:.2f}. Rehearsal − generic: {_r['vs_g']:+.2f} (p = {_r['p_vs_g']:.2f})."],
               (_r.get("verdict", ""), {"color": MUT})]
else: REH_TXT = ["Result pending."]

import numpy as np
def arm_row(k, name):
    x = np.array(json.load(open(os.path.join(D, "..", "..", "results", "souls_sim", f"eval_{k}.json")))["wins"], float).T
    v = x.mean(1); bs = np.random.default_rng(0).integers(0, len(v), (10000, len(v))); lo, hi = np.percentile(v[bs].mean(1), [2.5, 97.5])
    first = np.array([np.argmax(r) + 1 if r.any() else 99 for r in x]); med = np.median(first)
    return (name, f"{v.mean():.2f} [{lo:.2f}, {hi:.2f}]", f"{x[:, 0].mean():.2f}", f"{x[:, -1].mean():.2f}", f"{100 * (x.sum(1) == 0).mean():.0f}%", "never" if med > 8 else f"fight {med:.0f}")

# 1 ── Title
s = p.slides.add_slide(BL)
text(s, 0.7, 0.8, 12, 1.7, "Reading the Boss: Explicit Timing Inference Lets a Learned Agent Beat Unseen Souls-like Bosses", size=34, bold=True)
text(s, 0.7, 2.7, 5.4, 0.9, [[B("Aryan Singh")], "Cognitive AI · Final project · December 2026"], size=18, color=MUT, space=2)
rule(s, 0.7, 3.8, 1.2, VERM, 0.05)
text(s, 0.7, 3.95, 5.3, 2.6, ["Procedurally generated boss fights (SoulsSim)", "Bayesian timing inference + recurrent PPO policy + sampling planner",
                             [B("71%", VERM), " of fights won against 48 bosses never seen in training"]], size=17, space=10)
w, h = img(s, "gif_title.gif", 6.3, 2.7, w=6.43)
cap(s, 6.3, 2.75 + h, 6.43, "Final agent (small figure) vs. an unseen boss; SoulsSim state replayed in Godot.")
notes(s, "(20 s) Souls-like bosses: every boss is new, survival is timing. People beat a new boss within a few deaths. Question: can an agent built from computational-cognitive-science ingredients do this on bosses it has never seen, and which ingredient matters?")

# 2 ── Problem
s = slide("Problem: a POMDP whose hidden state is the boss program", 2, "Griffiths & Tenenbaum 2006 (optimal prediction of durations) · Schuck 2023 (SoulsGym) · Gezgin et al. 2026 (DSLE)", "Formulation")
eq(s, "pomdp", 0.6, 1.6, 0.92)
img(s, "fig_timeline.png", 0.6, 2.25, w=7.0)
eq(s, "tau", 0.75, 4.25, 1.05)
text(s, 0.6, 4.85, 7.2, 2.1, [[B("Latent that matters: "), "τ, the time until the current attack releases"],
                             [B("Test: "), "48 held-out boss seeds × 8 consecutive fights, difficulty δ = 0.8"],
                             [B("Human reference: "), "deaths to first win; play statistics from Elden Ring footage"]], size=15, space=6)
lab(s, 8.2, 1.55, "Assumptions")
text(s, 8.2, 1.95, 4.5, 4.9, [[B("A1  "), "Known generator: population prior over (W, H) available"],
                             [B("A2  "), "Deterministic wind-up W per move; hold H varies ±10%"],
                             [B("A3  "), "Move identity m, segment g and elapsed time e observed"],
                             [B("A4  "), "Move timings independent given b"],
                             [B("A5  "), "b fixed within and across fights vs. one boss"],
                             ("Under A2–A4 the posterior over a move's W collapses after one full observation.", {"color": MUT})], size=15, space=8)
notes(s, "(35 s) A boss is a latent program b drawn from a generator. For a given b the fight is a POMDP. Generalization objective: expected return over held-out bosses. The decisive latent is tau. Five assumptions, listed; A2-A4 make the posterior closed form.")

# 3 ── SoulsSim
s = slide("SoulsSim: a batched simulator with unlimited held-out bosses", 3, "Simulator only: no commercial game was run. Godot is used only to replay recorded states for video.", "Environment")
text(s, 0.6, 1.55, 6.6, 5.4, [
    [B("Dynamics  "), "PyTorch, batched over thousands of fights; 30 Hz physics, agent acts every 3 frames (10 Hz)"],
    [B("Agent  "), "54 actions = 9 lock-on directions × {none, roll, light, guard, heal, heavy}; HP, stamina, poise, flasks, roll i-frames"],
    [B("Bosses  "), "K ≤ 8 moves per boss from primitives; each move: wind-up W (≈12–40 frames), optional delayed release H, strike, recovery; combos and lunges"],
    [B("Rules v3  "), "Elden-Ring-length openings, posture, counter-hits (×2 dmg), timeout; difficulty δ scales damage, speed, aggression"],
    [B("Throughput  "), "≈9,000 agent steps/s on 4 CPU cores; 0.13 ms per env step"],
    [B("Reward  ")]], size=15, space=9)
eq(s, "rew", 0.75, 5.35, 0.95)
w, h = img(s, "gif_dodge.gif", 8.0, 1.55, w=4.73)
cap(s, 8.0, 1.58 + h, 4.73, "Reads a wind-up and rolls through the strike (unseen boss).")
img(s, "gif_win.gif", 8.95, 4.55, w=3.78)
cap(s, 7.45, 5.3, 1.4, "End of a won fight", size=12, h=1)
notes(s, "(30 s) Why a simulator: an unlimited supply of held-out bosses and fast batched training on CPU. Bosses are programs; the generator gives the population prior.")

# 3b ── SoulsSim II: generator, body, observation
s = slide("SoulsSim: the boss generator, the body and what the agent observes", 3, "Ranges at δ = 1; wind-up ∝ 1/δ, recovery ∝ 1/√δ, damage ∝ δ. Training draws a fresh boss every episode; test ids ≥ 10⁶ are never trained on.", "Environment")
img(s, "sfig/env_gen.png", 0.6, 1.45, w=12.1)
lab(s, 0.6, 4.75, "Boss program b (per boss)")
table(s, [("Parameter", "Range"), ("Moves × combos", "6 moves; 6 combos of 1–4 moves"), ("Wind-up W", "10–30 frames (0.33–1.0 s)"),
          ("Delayed release H", "0–24 f, on 40% of moves"), ("Reach / lunge", "2.2–4 m / 1–4 m; 15% AoE"), ("Damage, HP", "14–34 per hit; 700–1,200 HP")], 0.6, 5.1, 4.6, 1.85, size=11, colw=[1.7, 2.9])
lab(s, 5.45, 4.75, "Agent body (knight)")
table(s, [("Action", "Timing"), ("Roll", "24 f, invulnerable f 2–14"), ("Light / heavy", "10 / 22 f start; 40 / 70 dmg"),
          ("Guard, heal", "stamina; 4 flasks"), ("Input latency", "2 steps (0.2 s)")], 5.45, 5.1, 3.4, 1.55, size=11, colw=[1.25, 2.15])
lab(s, 9.1, 4.75, "Observation x ∈ ℝ⁵⁸")
table(s, [("Group", "Dims"), ("Boss geometry + pose", "17"), ("Player state", "12"), ("Arena wall, clock", "4"),
          ("Queued presses", "16"), ("Reader φ / Bayes (τ̂, σ̂)", "7 / 2")], 9.1, 5.1, 3.63, 1.85, size=11, colw=[2.83, 0.8])
notes(s, "(30 s) Every boss is a program: six moves with their own wind-up, optional delayed release, reach and damage, chained into combos. The histograms are the 48 test bosses. The policy sees the boss's pose, not its timings; timings come only from the reader.")

# 3c ── What the arena feeds the agent (one concrete frame)
s = slide("Input: what the arena gives the agent at one decision step", 3, "Example: final agent vs. held-out boss 1,000,500, fight 2, decision step at frame 9 of the wind-up of move 1. Values as fed to the network (normalized).", "Environment")
table(s, [("Group (dims)", "Features", "Value at this step", "Meaning"),
          ("Boss geometry (5)", "distance/10; boss facing (fwd, right); boss velocity", "0.26; (1.00, 0.00); (0, 0)", "2.6 m away, facing me, standing still"),
          ("Boss animation (8)", "pose vector: per-move basis + drift with progress", "(0.60, 0.08, 0.29, 0.66, …)", "the only cue to which move and how far in"),
          ("Boss status (4)", "attacking?, staggered?, HP fraction, posture", "1, 0, 0.96, 0 (hidden)", "attacking; posture is hidden, as in Elden Ring"),
          ("Player (12)", "HP, stamina, flasks; state one-hot (8); time in state", "1.00, 0.85, 1.00; LIGHT; 0.6", "mid light attack (18 frames in)"),
          ("Arena + clock (4)", "distance to wall; wall direction (2); time / 300 s", "0.77; (−0.99, 0.12); 0.005", "wall behind me, 1.5 s into the fight"),
          ("Queued presses (16)", "my next 2 inputs (0.2 s latency): direction + button", "back + none, back + none", "body is about to step back"),
          ("Reader φ (7)", "read?, sightings, wₘ, hₘ min/max, elapsed e, countdown τᴿ", "1, 5, 25.2 f, 0, 0, 9 f, 16.2 f", "see next slide"),
          ("Bayes (2)", "posterior mean τ̂, s.d. σ̂ of time to hit", "16.2 f, 1.1 f", "see next slide")],
      0.6, 1.5, 12.1, 4.3, size=11, colw=[1.9, 4.0, 3.0, 3.2])
lab(s, 0.6, 6.0, "Hidden from the agent", VERM)
text(s, 0.6, 6.3, 12.1, 0.75, "The boss program b (every move's wind-up W, delayed release H, reach, damage, combo table), the hold drawn for the current swing, which move comes next, and boss posture. True time to hit at this step: 17.1 frames.", size=12)
notes(s, "(30 s) Concretely, this is the 58-number vector at one step. Everything except the last nine numbers is raw game state the arena exposes. Note what is not there: no timings. The boss's wind-up lengths are part of the hidden program and must be inferred.")

# 3d ── What the agent infers and how
s = slide("Inference: what the agent computes from what it has seen", 3, "Under A3 the reader is given move identity m, segment g and elapsed frames e (in SoulsSim each move has a distinct pose, so identity is visible); it does not see W or H directly.", "Inference")
table(s, [("Inferred quantity", "From which signal", "Update rule", "This step (move 1)"),
          ("Wind-up of move m:  wₘ", "length of each completed wind-up segment", "wₘ ← observed duration (exact under A2)", "25.2 f  (true 26.1)"),
          ("Delayed release:  hₘ_min, hₘ_max", "length of each hold segment", "running min / max over sightings", "0, 0 after 4 sightings: never delays"),
          ("Sightings, combo table", "move starts; move sequences", "count; set of observed sequences", "5 sightings; 5 combos; moves 1, 2, 4, 5 read"),
          ("Countdown to the hit:  τᴿ", "wₘ, hₘ_min, elapsed e", "τᴿ = (wₘ − e)₊ + hₘ_min", "(25.2 − 9) + 0 = 16.2 f  (true 17.1)"),
          ("Posterior predictive:  τ̂, σ̂", "τᴿ if read; else population prior table", "read: τ̂ = τᴿ, σ̂² = 1 + (0.06 hₘ + 0.5)²\nunread: τ̂ = E[W − e | W > e] + E[H]", "16.2 f, 1.1 f  (if unread: 21.9 f, 10.3 f)"),
          ("Boss hypotheses for the planner", "whole reader record", "read moves keep read values; unread moves (0, 3) drawn from the generator", "4 imagined bosses per decision"),
          ("Internal belief  hₜ (GRU)", "the 58-d input stream", "learned (PPO + auxiliary losses)", "aux time-to-hit head: MAE ≈ 8 f")],
      0.6, 1.5, 12.1, 4.6, size=11, colw=[2.6, 2.7, 3.9, 2.9])
text(s, 0.6, 6.25, 12.1, 0.75, [[B("Error here: "), "0.9 frames (28 ms), inside the 13-frame (0.43 s) roll invulnerability. The policy decides to roll from τᴿ; zeroing that one feature drops wins from 0.63 to 0.005."]], size=12)
notes(s, "(40 s) What is inferred and how. Each time a wind-up finishes, the reader stores its length; because wind-ups are fixed per move, that single number is the posterior. At this step the countdown says 16 frames; the truth is 17. For a move it has never seen, the agent falls back on the population prior conditioned on the elapsed time, which is broad.")

# 4 ── Agent overview
s = slide("Agent: explicit inference about the boss feeds fast learned control", 4,
          "Griffiths & Tenenbaum 2006 · Allen, Smith & Tenenbaum 2020 (sample, simulate, update) · Lieder & Griffiths 2020 (resource rationality)", "Architecture")
img(s, "arch2.png", 1.3, 1.45, w=10.7)
notes(s, "(30 s) Left: explicit, interpretable inference about this boss. Right: control. The policy acts every step; the planner is called only when a known attack is coming. The next two slides give the math.")

# 5 ── Inference I
s = slide("Inference I: optimal time-to-hit prediction under a prior", 5, "Prior tabulated once (e = 0…89 frames, 4,096 bosses); posterior closed form under A2; cost < 0.01 ms.", "Inference")
lab(s, 0.6, 1.5, "Before the move has been seen: condition the population prior on elapsed time e", BLUE)
eq(s, "prior", 0.75, 1.9, 1.0)
lab(s, 0.6, 3.0, "After one full sighting (reader record 𝓡ₜ): the posterior collapses", VERM)
eq(s, "post", 0.75, 3.4, 0.95)
text(s, 0.6, 4.05, 6.4, 2.9, [[B("Reader  "), "per move m: read flag, count, wind-up wₘ, min/max hold; resets per boss, persists across its 8 fights"],
                             [B("Uncertainty  "), "σ̂² = Var[W − e | W > e] + Var[H] (unread);  1 + sₘ², sₘ = 0.06 hₘ + 0.5 (read)"],
                             [B("Policy input  "), "x = [o, φ (7 reader features), τ̂, σ̂]; for a read move τ̂ equals the reader countdown τᴿ"]], size=14, space=7)
img(s, "sfig/tau_curve.png", 8.25, 3.95, w=4.3)
notes(s, "(45 s) This is Griffiths and Tenenbaum's optimal prediction: the expected remaining duration given the event has lasted e. Unread moves get the broad conditional expectation; after one sighting the countdown is exact. Note that for read moves the Bayesian input and the reader countdown carry the same number; this matters for the ablations.")

# 6 ── Inference II
s = slide("Inference II: plan by sampling bosses from the reader", 6, "Particles: read moves keep their read timings; unread moves are resampled from the generator prior (Doucet et al. 2001).", "Inference")
eq(s, "plan", 0.75, 1.55, 1.0)
text(s, 0.6, 2.55, 6.3, 4.4, [
    [B("Sample  "), "P = 4 bosses b⁽ᵖ⁾ ~ q(b | 𝓡ₜ): clone the simulator state, replace the boss"],
    [B("Simulate  "), "each of k = 6 candidates (policy top-k ∪ side/back rolls), then follow π_θ for T = 10 steps (1 s)"],
    [B("Update  "), "score by mean return + γᵀ V_θ over particles; act on the best"],
    [B("Metareasoning gate  "), "plan only when the boss is mid-attack and that move is read: simulation is then informative and decision-relevant"],
    [B("Safety  "), "never start an attack into a wind-up the network itself perceives (aux head, not true state)"]], size=14, space=8)
lab(s, 7.3, 2.55, "Cost per decision (1 CPU thread, batch 48)")
text(s, 7.3, 2.95, 5.4, 2.5, [["Instinct policy  ", B("0.023 ms")], ["Reader + predictor  ", B("< 0.01 ms")], ["Planner (24 rollouts)  ", B("6.0 ms = 260×")],
                             ["Simulator step  ", B("0.13 ms")], ["Decision budget  ", B("100 ms")]], size=15, space=6)
cap(s, 7.3, 5.2, 5.4, "Planning is sample–simulate–update (Allen et al. 2020); the gate is a resource-rational policy for when to think (Lieder & Griffiths 2020).", size=12, h=0.9)
notes(s, "(35 s) The planner is a particle approximation to the belief over bosses, rolled out in the true simulator, so its errors come from belief uncertainty, not model error. It costs 260 times an instinct decision, so it only runs when a read attack is under way.")

# 7 ── Model & training
s = slide("Model: a recurrent policy network trained by PPO", 7, "All training on 3–4 CPU threads, no GPU. *Stage M stopped at the 2 h job limit (33.4M of 40M steps); its curve tracks Stage B at matched steps.", "Model")
img(s, "arch3.png", 0.6, 1.45, w=12.1)
text(s, 0.6, 4.42, 12.1, 0.95, [[B("One decision (every 100 ms):  "), "xₜ (58 numbers)  →  zₜ = MLP(xₜ)  →  hₜ = GRU(zₜ, hₜ₋₁)  →  ℓₜ = LN(W [zₜ ; hₜ])  →  aₜ = argmax π_θ(ℓₜ)"],
                               [("0.75M parameters, 0.023 ms per decision. Memory: the GRU state hₜ holds the current fight; the reader holds the boss across fights. Auxiliary heads only shape training.", {"color": MUT})]], size=13, space=3)
rows = [("Run", "Init", "Bayes input", "Steps", "Curriculum δ", "Wall clock"), ("Stage A", "scratch", "no", "40M", "0.7", "≈2 h"),
        ("Stage B (final)", "Stage A", "yes", "+40M", "0.7 → 0.8", "≈2 h"), ("Stage M (control)", "Stage A", "no", "+33M*", "0.7 → 0.8", "≈1.7 h")]
tb = s.shapes.add_table(4, 6, Inches(0.6), Inches(5.5), Inches(8.2), Inches(1.4)).table
for i, r in enumerate(rows):
    for j, c in enumerate(r):
        cell = tb.cell(i, j); cell.text = c; para = cell.text_frame.paragraphs[0]; para.font.size = Pt(12); para.font.name = "Arial"
        para.font.bold = i == 0; para.font.color.rgb = INK; cell.fill.solid(); cell.fill.fore_color.rgb = RGBColor(0xF2, 0xF2, 0xF2) if i == 0 else RGBColor(0xFF, 0xFF, 0xFF)
text(s, 9.1, 5.5, 3.6, 1.5, [[B("Shaping  "), "HP cost 0.05, dodge bonus 0.5, roll cost 0.02, punish 1.5, opening/dodge BC teacher, footage style prior 0.03"],
                             [B("PPO  "), "clipped surrogate + value + entropy + aux losses; γ 0.995, λ 0.95, clip 0.2, lr 3e-4, 1,024 envs × 64 steps"]], size=11, space=4)
notes(s, "(30 s) Encoder, GRU belief, latent, policy and value heads, plus two auxiliary heads that predict the time to hit and the boss segment. Stage A then Stage B adds the Bayesian inputs; Stage M repeats Stage B without them, to separate input from training.")

# 8 ── Results
s = slide("Result: 71% of fights won against unseen bosses", 8, "Bootstrap: 10,000 resamples over bosses. Hybrid = policy + gated planner; instinct = policy alone (greedy).", "Results")
img(s, "sfig/win.png", 0.6, 1.5, w=6.1)
img(s, "sfig/fights.png", 6.9, 1.5, w=5.8)
text(s, 0.6, 5.55, 12.1, 1.4, [[B("Median boss beaten on fight 1. "), "Hybrid − instinct = +0.07 (permutation p = 0.16); for Stage A +0.19 (p < 10⁻⁴): planning matters less once timing is usable."],
                              [B("Across deaths: "), "one-shot improvement after the first death from the carried-over posterior (+0.10 vs. resetting it; slide 15)."]], size=14, space=6)
notes(s, "(40 s) 71 percent hybrid, 64 percent instinct, on bosses never seen. Stage A, half the training, 3 percent. Per-fight curves are flat: all adaptation happens within a fight.")

# 8b ── Results II: per boss
s = slide("Per-boss results: bosses fall on the first attempt or never", 8, "Same evaluation as the previous slide (48 unseen bosses × 8 consecutive fights, δ = 0.8, greedy actions, one seed).", "Results")
img(s, "sfig/perboss_dist.png", 1.0, 1.42, w=11.2)
table(s, [("Agent", "Win rate [95% CI]", "Fight 1", "Fight 8", "Never won", "Median first win")] + [arm_row(k, n_) for k, n_ in (("final_b_hybrid", "Final, hybrid"), ("final_b_instinct", "Final, instinct"), ("final_m_instinct", "Stage M (control), instinct"), ("final_a_hybrid", "Stage A, hybrid"), ("final_a_instinct", "Stage A, instinct"))], 0.6, 4.75, 8.3, 2.15, size=11, colw=[2.6, 1.6, 0.9, 0.9, 1.0, 1.3])
text(s, 9.15, 4.75, 3.6, 2.2, [[B("Bimodal outcome: "), "21 of 48 bosses are beaten in all 8 fights by the hybrid, 4 never."],
                             [B("Cumulative: "), "73% of bosses fall in fight 1 and 92% by fight 8 (hybrid), while the per-fight win rate stays flat: later first wins are chance, not improvement."]], size=12, space=6)
notes(s, "(30 s) Breaking the headline down by boss: outcomes are bimodal. A boss is either solved from the first fight or not at all, which already hints at the missing cross-fight learning.")

# 9 ── Ablations
fmline = (f"Matched control (Stage M, same training without the Bayesian input): {FM['win']:.2f}. Training explains +0.53 of the +0.60; the input adds +{FM['diff']:.2f} (p = {FM['perm_p']:.2f}), and only during training." if FM else
          "The 3% → 64% gain from Stage A to B was training, not the Bayesian input (matched control running).")
s = slide("Ablations: the policy depends entirely on the reader's countdown", 9, "Inputs of the frozen final policy changed at test time; instinct, 48 bosses × fights 1–4.", "Results")
img(s, "sfig/abl.png", 0.6, 1.5, w=8.2)
img(s, "sfig/noise.png", 9.05, 1.5, w=3.65)
text(s, 9.05, 4.4, 3.65, 2.6, [[B("Countdown τᴿ zeroed: "), "0.63 → 0.005"], [B("Bayesian input zeroed or noised: "), "no change (redundant copy of τᴿ for read moves)"],
                              [B("Set to prior: "), "0.24 (σ̂ used as a confidence flag)"]], size=13, space=6)
text(s, 0.6, 4.75, 8.2, 2.2, [[B("Correction to our first headline. ", VERM), fmline],
                              ("Test-time ablation of the trained network is the cheap, decisive check before crediting a component.", {"color": MUT})], size=14, space=6)
notes(s, "(45 s) The central analysis. Remove the reader's countdown and the agent essentially never wins; remove the Bayesian input, or add up to half a second of noise to it, and nothing changes. So our first story, that the prior was decisive, was wrong.")

# 10 ── Mechanism + error analysis
s = slide("Why it works (47 ms timing) and where it fails (fast bosses)", 10, "Swing audit on held-out boss ids 1,002,000+. Per-boss analysis over 10 boss-program features with Holm correction.", "Analysis")
img(s, "sfig/timing.png", 0.6, 1.5, w=5.6)
img(s, "sfig/swings.png", 0.6, 4.25, w=5.6)
img(s, "sfig/perboss.png", 6.75, 1.5, w=5.95)
text(s, 6.75, 5.9, 5.95, 1.1, [[B("Bosses with mean wind-up < 0.8 s: "), "30% wins vs. 74% (n = 11 vs. 37). Logistic regression: only mean wind-up has a CI excluding 0 (β = 1.49 [0.88, 2.44])."]], size=13)
notes(s, "(35 s) One observation through the right model beats the network's own learned estimate by a factor of 5.7, and the agent rolls through 73 percent of swings. Failure: fast bosses. The information is there; the time to act on it is not.")

# 10b ── Learning across deaths
s = slide("Across deaths: one-shot learning from the carried-over posterior", 10, "48 held-out bosses × 4 independent runs × 8 fights, instinct. Adapter: per-boss logit bias by boss move, network frozen, PPO on ≈10 practice fights per boss between deaths.", "Analysis")
img(s, "sfig/deaths2.png", 0.6, 1.45, w=12.1)
text(s, 0.6, 5.5, 5.9, 1.5, [[B("Belief carry-over: "), "keeping the reader's posterior lifts fights 2–8 by +0.10 [0.07, 0.14] over a reader reset each fight (p < 10⁻⁴)."],
                             [B("Then it stops: "), "one sighting pins a move (A2), so 99.8% of fight-2 swings are already read."]], size=12, space=5)
text(s, 6.8, 5.5, 5.9, 1.5, [[B("Policy change between deaths: "), "a per-boss strategy adapter adds +0.04 [0.01, 0.08] (rehearsing imagined bosses) and +0.07 [0.04, 0.10] (true boss, upper bound)."],
                             ("Whole-network rehearsal, RL²-style memory and an LLM coach: no reliable gain.", {"color": MUT})], size=12, space=5)
notes(s, "(40 s) Does the agent learn across deaths? Yes, once: carrying its posterior into the next fight lifts the win rate by 10 points versus resetting it. Then the posterior is exhausted. To go further the policy must change; a small per-boss strategy adapter trained between deaths adds a few points. People keep improving long after their beliefs settle.")

# 11 ── LLM coach + humans
s = slide("An LLM coach does not help; play is human-timed but over-cautious", 11, "Coach: Claude Sonnet 5.5 via headless Claude Code CLI, 1 call per boss per fight; 48 bosses × 4 fights. Human data: Elden Ring footage.", "Analysis")
img(s, "sfig/coach.png", 0.6, 1.5, w=5.2)
img(s, "sfig/human.png", 6.15, 1.5, w=6.55)
text(s, 0.6, 5.4, 5.3, 1.6, [[B("Method: "), "text summary of each fight → JSON knobs (planner moves, attack bans, punish bias, heal threshold)."],
                             [B("Result: "), "fights 2–4 vs. no coach −0.01 [−0.11, 0.10], p = 1.0; 144/144 answers valid and sensible."]], size=13, space=5)
text(s, 6.15, 4.75, 6.55, 2.2, [[B("Human-like: "), "roll lead 0.27–0.30 s (humans 0.30 s)."],
                               [B("Not human-like: "), "0.89 rolls per strike (0.49); 0.06–0.12 attacks per opening (0.61); idle 53–62% (31%)."]], size=13, space=5)
notes(s, "(35 s) The coach gives the agent the slow reflective loop people have between deaths; its advice was specific and correct but strategy knobs cannot change reflexes. Versus humans: same dodge timing, far more cautious.")

# 12 ── Conclusions
s = slide("Conclusions: what this says about inference and control", 12, "Code, logs, checkpoints, paper (NeurIPS format): github.com/heyaryansingh/cog-ai-souls", "Summary")
pts = [("Explicit inference beats amortized inference when the likelihood is sharp.",
        "One sighting through the correct generative model predicts the hit to 1.4 frames; the network's own learned estimate is off by 8. The policy learned to route all timing through the explicit posterior (countdown removed: 0.63 → 0.005)."),
       ("Redundant inference is ignored at test time but can still help learning.",
        "The Bayesian channel duplicates the countdown for read moves, and the frozen policy ignores it; yet training with it is worth +0.07 over a matched control. Credit assignment needs test-time ablation plus matched training."),
       ("Planning is most valuable when the policy cannot yet use the belief.",
        "The sample–simulate planner adds +0.19 to the weaker Stage A policy and +0.07 to the final one: simulation and amortization substitute, as dual-process accounts predict."),
       ("Inferring the world is not learning to act in it.",
        "Carrying the posterior across deaths gives a one-shot +0.10 jump, then the belief is exhausted; boss-specific policy updates add only +0.04. People keep improving after their beliefs settle, so what they learn from later deaths must be a fast change of policy (spacing, commitment).")]
y = 1.55
for i, (h_, b_) in enumerate(pts):
    text(s, 0.6, y, 0.5, 0.5, B(str(i + 1), VERM), size=22)
    text(s, 1.15, y, 11.6, 1.25, [[B(h_)], (b_, {"color": MUT})], size=16, space=3); y += 1.3
text(s, 0.6, 6.6, 12.1, 0.45, "Limitations: simulator only; deterministic wind-ups and observed move identity (A2–A3); one training seed per stage; unseeded planner (±5 points).", size=12, color=MUT)
notes(s, "(30 s) Four take-aways about cognition. One: with a sharp likelihood, explicit inference beats what a network amortizes. Two: redundant explicit inference gets ignored, though it can help training. Three: planning substitutes for a policy that can't yet use the belief. Four: inferring the boss is not learning to fight it; the missing human ingredient is policy learning between deaths.")

# ── Appendix
s = slide("Appendix", 13, None, "Backup slides")
text(s, 0.6, 1.6, 12, 4, ["A1  Training curves and curriculum", "A2  Statistical tests", "A3  LLM coach prompt and knobs", "A4  Related work"], size=20, space=12)

s = slide("A1  Training curves: held-out win rate and difficulty", 14, "Held-out evaluation with the stochastic policy every 10 updates; light: raw, dark: 5-point moving average.", "Appendix")
img(s, "sfig/training.png", 0.6, 1.6, w=12.1)
text(s, 0.6, 6.25, 12.1, 0.7, "Stage B raises δ by 0.05 whenever training win rate exceeds 0.25, reaching 0.8 at ≈13M steps. Restarting the curriculum from the final model collapsed held-out wins (0.38 → 0.12).", size=13)

s = slide("A2  Statistical tests (48 bosses, paired)", 15, "Permutation: two-sided sign-flip test, 20,000 permutations. Wilcoxon signed-rank on per-boss win rates.", "Appendix")
rows = [("Comparison", "Difference", "Permutation p", "Wilcoxon p"), ("Final vs. Stage A (instinct)", "+0.604", "< 10⁻⁴", "4.8 × 10⁻⁹"),
        ("Final vs. Stage M (instinct)", f"{FM['diff']:+.3f}" if FM else "pending", f"{FM['perm_p']:.3f}" if FM else "–", f"{FM['wil']:.3f}" if FM else "–"),
        ("Hybrid vs. instinct (final)", "+0.070", "0.16", "0.12"), ("Hybrid vs. instinct (Stage A)", "+0.190", "< 10⁻⁴", "1.6 × 10⁻⁶"),
        ("Final vs. punish fine-tune", "+0.083", "0.09", "0.13"), ("Slope per fight, instinct", "+0.006", "0.50", "–"), ("Slope per fight, hybrid", "−0.015", "0.048", "–"),
        ("LLM coach vs. none (fights 2–4)", "−0.007", "1.0", "–"), ("Rule coach vs. none (fights 2–4)", "−0.014", "0.90", "–")]
tb = s.shapes.add_table(len(rows), 4, Inches(0.6), Inches(1.6), Inches(10), Inches(0.42 * len(rows))).table
for i, r in enumerate(rows):
    for j, c in enumerate(r):
        cell = tb.cell(i, j); cell.text = c; para = cell.text_frame.paragraphs[0]; para.font.size = Pt(14); para.font.name = "Arial"; para.font.bold = i == 0
        para.font.color.rgb = INK; cell.fill.solid(); cell.fill.fore_color.rgb = RGBColor(0xF2, 0xF2, 0xF2) if i == 0 else RGBColor(0xFF, 0xFF, 0xFF)

s = slide("A3  LLM coach: interface between language and the agent", 16, "scripts/souls_llm_coach.py; arms share the seed, so fight 1 differs only by planner sampling noise.", "Appendix")
text(s, 0.6, 1.6, 6.0, 5.3, [[B("Input per boss: ")], "per move: read wind-up and delay, uses, hits taken and what the agent was doing, rolls/blocks; damage in openings vs. mid-strike; outcome; previous knobs",
                             [B("Output (JSON): ")], "plan_moves · no_attack_moves · punish_bias ∈ [0, 3] · heal_below ∈ [0.2, 1]",
                             [B("Arms: ")], "none · rule-based (same knobs) · LLM"], size=14, space=5)
text(s, 6.9, 1.6, 5.8, 5.3, [[B("Example answer (verbatim): ")],
                             ("“0 hits landed in openings and 21 mid-attack means it is trading blows instead of punishing recoveries, so raise punish_bias. Moves 1 and 2 have delayed releases (0.56 s and 0.67 s) that caused most hits taken, so use the careful planner on them and forbid starting attacks during move 2's wind-up.”", {"italic": True, "color": MUT}),
                             [B("LLM vs. rule: ")], "attack bans in 84% vs. 19% of answers; mean punish bias 2.3 vs. 1.0"], size=14, space=6)

s = slide("A4  Related work", 17, None, "Appendix")
rows = [("", "Domain", "Unseen opponents", "Explicit Bayes", "Planning", "Real-time policy", "Human comparison"),
        ("DSLE baselines (Gezgin 2026)", "Dark Souls R", "no", "no", "no", "yes", "no"), ("Skill graphs (Najar 2026)", "Dark Souls III", "partly", "no", "no", "yes", "no"),
        ("EMPA (Tsividis 2021)", "Atari-like", "yes", "yes", "yes", "no", "yes"), ("SSUP (Allen 2020)", "Physical tools", "yes", "yes", "yes", "no", "yes"),
        ("VariBAD (Zintgraf 2020)", "Control", "yes", "partly", "no", "yes", "no"), ("DreamerV3 (Hafner 2025)", "Many", "no", "no", "yes", "yes", "no"),
        ("This work", "SoulsSim", "yes", "yes", "yes", "yes", "yes")]
tb = s.shapes.add_table(len(rows), 7, Inches(0.6), Inches(1.6), Inches(12.1), Inches(0.45 * len(rows))).table
for i, r in enumerate(rows):
    for j, c in enumerate(r):
        cell = tb.cell(i, j); cell.text = c; para = cell.text_frame.paragraphs[0]; para.font.size = Pt(13); para.font.name = "Arial"; para.font.bold = i == 0 or i == len(rows) - 1
        para.font.color.rgb = INK; cell.fill.solid(); cell.fill.fore_color.rgb = RGBColor(0xF2, 0xF2, 0xF2) if i == 0 else RGBColor(0xFF, 0xFF, 0xFF)
from notes import NOTES   # speaker notes (5-min talk)
import re as _re
_t = 0
for i_, (s_, t_) in enumerate(zip(p.slides, NOTES)):
    body = _re.sub(r"^\[.*?\]\s*", "", t_)
    if i_ < 17:   # main slides: start time and length at 2.5 words/s
        d = round(len(body.split()) / 2.5); t_ = f"[{_t // 60}:{_t % 60:02d}, {d} s] {body}"; _t += d
    s_.notes_slide.notes_text_frame.text = t_
p.save(OUT); print("wrote", OUT, round(os.path.getsize(OUT) / 1e6, 1), "MB")
