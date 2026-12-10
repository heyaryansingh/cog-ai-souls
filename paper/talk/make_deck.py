"""Research talk (.pptx, imports into Google Slides; animated GIF clips play in both). 11 main slides + appendix.
Run: python paper/talk/make_deck.py  (needs sfig/*.png from make_slide_figs.py, eqs/*.png, arch2/arch3.png; optional final_m.json)"""
import json, os, sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from PIL import Image

D = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(D, "SoulsSim_talk.pptx")
FM = json.load(open(os.path.join(D, "final_m.json"))) if os.path.exists(os.path.join(D, "final_m.json")) else None
INK, MUT, LIGHT, VERM, BLUE, GREEN = (RGBColor.from_string(c) for c in ["222222", "666666", "D9D9D9", "D55E00", "0072B2", "009E73"])
p = Presentation(); p.slide_width, p.slide_height = Inches(13.333), Inches(7.5); BL = p.slide_layouts[6]
N = 17; SC = 1.6 / 400   # equation images: rendered at 400 dpi, shown at 1.6x 10 pt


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


def slide(title, n, foot=None, section=None):
    s = p.slides.add_slide(BL)
    if section: text(s, 0.6, 0.28, 8, 0.3, section.upper(), size=11, color=VERM, bold=True)
    text(s, 0.6, 0.5, 12.1, 0.75, title, size=26, bold=True, anchor=MSO_ANCHOR.BOTTOM)
    rule(s, 0.6, 1.3, 12.13)
    text(s, 11.7, 7.08, 1.03, 0.3, f"{n} / {N}", size=10, color=MUT, align=PP_ALIGN.RIGHT)
    if foot: text(s, 0.6, 7.08, 10.9, 0.3, foot, size=10, color=MUT)
    return s


def cap(s, x, y, w, t, size=12, color=MUT, align=PP_ALIGN.LEFT, h=0.5): return text(s, x, y, w, h, t, size=size, color=color, align=align)


def lab(s, x, y, t, color=INK): return text(s, x, y, 12, 0.32, t, size=13, bold=True, color=color)


def notes(s, t): s.notes_slide.notes_text_frame.text = t


B = lambda t, c=INK: (t, {"bold": True, "color": c})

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
s = slide("Model and training: recurrent PPO, two stages + a control", 7, "All training on 4 CPU threads, no GPU. Checkpoints and logs in the repository.", "Training")
img(s, "arch3.png", 0.6, 1.5, w=12.1)
eq(s, "ppo", 0.75, 4.95, 0.95)
rows = [("Run", "Init", "Bayes input", "Steps", "Curriculum δ", "Wall clock"), ("Stage A", "scratch", "no", "40M", "0.7", "≈2 h"),
        ("Stage B (final)", "Stage A", "yes", "+40M", "0.7 → 0.8", "≈2 h"), ("Stage M (control)", "Stage A", "no", "+40M", "0.7 → 0.8", "≈1.8 h")]
tb = s.shapes.add_table(4, 6, Inches(0.6), Inches(5.55), Inches(8.2), Inches(1.4)).table
for i, r in enumerate(rows):
    for j, c in enumerate(r):
        cell = tb.cell(i, j); cell.text = c; para = cell.text_frame.paragraphs[0]; para.font.size = Pt(12); para.font.name = "Arial"
        para.font.bold = i == 0; para.font.color.rgb = INK; cell.fill.solid(); cell.fill.fore_color.rgb = RGBColor(0xF2, 0xF2, 0xF2) if i == 0 else RGBColor(0xFF, 0xFF, 0xFF)
text(s, 9.1, 5.5, 3.6, 1.5, [[B("Shaping  "), "HP cost 0.05, dodge bonus 0.5, roll cost 0.02, punish 1.5, opening/dodge BC teacher, footage style prior 0.03"],
                             [B("PPO  "), "γ 0.995, λ 0.95, clip 0.2, lr 3e-4, 1,024 envs × 64 steps"]], size=11, space=4)
notes(s, "(30 s) Encoder, GRU belief, latent, policy and value heads, plus two auxiliary heads that predict the time to hit and the boss segment. Stage A then Stage B adds the Bayesian inputs; Stage M repeats Stage B without them, to separate input from training.")

# 8 ── Results
s = slide("Result: 71% of fights won against unseen bosses", 8, "Bootstrap: 10,000 resamples over bosses. Hybrid = policy + gated planner; instinct = policy alone (greedy).", "Results")
img(s, "sfig/win.png", 0.6, 1.5, w=6.1)
img(s, "sfig/fights.png", 6.9, 1.5, w=5.8)
text(s, 0.6, 5.55, 12.1, 1.4, [[B("Median boss beaten on fight 1. "), "Hybrid − instinct = +0.07 (permutation p = 0.16); for Stage A +0.19 (p < 10⁻⁴): planning matters less once timing is usable."],
                              [B("Flat learning curve: "), "per-boss slope +0.006 / fight (p = 0.50) despite the persistent reader; people improve every attempt."]], size=14, space=6)
notes(s, "(40 s) 71 percent hybrid, 64 percent instinct, on bosses never seen. Stage A, half the training, 3 percent. Per-fight curves are flat: all adaptation happens within a fight.")

# 9 ── Ablations
fmline = (f"Matched control (Stage M, no Bayesian input): {FM['win']:.2f} vs. 0.64 for the final agent." if FM else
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
s = slide("Conclusions", 12, "Code, logs, checkpoints, paper (NeurIPS format): github.com/heyaryansingh/cog-ai-souls", "Summary")
text(s, 0.6, 1.6, 12.1, 3.4, [[B("1   ", VERM), "Explicit within-fight timing inference lets a learned agent beat 71% of fights on unseen bosses."],
                             [B("2   ", VERM), "Test-time ablations locate its competence in one input and overturned our first headline."],
                             [B("3   ", VERM), "The human ingredient still missing is learning between deaths; an LLM coach's strategy knobs do not supply it."]], size=22, space=20)
lab(s, 0.6, 5.0, "Limitations", MUT)
text(s, 0.6, 5.35, 12.1, 1.5, ["Simulator only; deterministic wind-ups and observed move identity (A2–A3); one training seed per stage; unseeded planner (±5 points between runs)."], size=14, color=MUT)
notes(s, "(15 s) Three points. Thank you.")

# ── Appendix
s = slide("Appendix", 13, None, "Backup slides")
text(s, 0.6, 1.6, 12, 4, ["A1  Training curves and curriculum", "A2  Statistical tests", "A3  LLM coach prompt and knobs", "A4  Related work"], size=20, space=12)

s = slide("A1  Training curves: held-out win rate and difficulty", 14, "Held-out evaluation with the stochastic policy every 10 updates; light: raw, dark: 5-point moving average.", "Appendix")
img(s, "sfig/training.png", 0.6, 1.6, w=12.1)
text(s, 0.6, 6.25, 12.1, 0.7, "Stage B raises δ by 0.05 whenever training win rate exceeds 0.25, reaching 0.8 at ≈13M steps. Restarting the curriculum from the final model collapsed held-out wins (0.38 → 0.12).", size=13)

s = slide("A2  Statistical tests (48 bosses, paired)", 15, "Permutation: two-sided sign-flip test, 20,000 permutations. Wilcoxon signed-rank on per-boss win rates.", "Appendix")
rows = [("Comparison", "Difference", "Permutation p", "Wilcoxon p"), ("Final vs. Stage A (instinct)", "+0.604", "< 10⁻⁴", "4.8 × 10⁻⁹"),
        ("Final vs. Stage M (instinct)", f"{0.64 - FM['win']:+.3f}" if FM else "pending", "–", "–"),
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
p.save(OUT); print("wrote", OUT, round(os.path.getsize(OUT) / 1e6, 1), "MB")
