"""5-minute research talk as .pptx (academic conference style; imports into Google Slides: Arial, text boxes, PNG figures).
Run: python paper/talk/make_deck.py [out.pptx]   (figures from make_talk_figs.py; optional final_m.json for the matched control)"""
import json, os, sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from PIL import Image

D = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(D, "SoulsSim_talk.pptx")
FM = json.load(open(os.path.join(D, "final_m.json"))) if os.path.exists(os.path.join(D, "final_m.json")) else None
INK, MUT, LIGHT, VERM, BLUE, GREEN = (RGBColor.from_string(c) for c in ["1A1A1A", "5F6368", "D9D9D9", "D55E00", "0072B2", "009E73"])
p = Presentation(); p.slide_width, p.slide_height = Inches(13.333), Inches(7.5); BL = p.slide_layouts[6]
SHORT = "Singh · Reading the Boss: explicit timing inference for unseen souls-like bosses"
N_SLIDES = 9


def text(s, x, y, w, h, paras, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT, space=6, anchor=MSO_ANCHOR.TOP):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.02)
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


def rule(s, x, y, w, color=LIGHT, hgt=0.012):
    r = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(hgt)); r.fill.solid(); r.fill.fore_color.rgb = color; r.line.fill.background()


def slide(title, n, refs=None):
    s = p.slides.add_slide(BL)
    text(s, 0.6, 0.35, 12.1, 0.9, title, size=28, bold=True, anchor=MSO_ANCHOR.BOTTOM)
    rule(s, 0.6, 1.3, 12.13); rule(s, 0.6, 7.0, 12.13)
    text(s, 0.6, 7.03, 10.5, 0.3, SHORT, size=10, color=MUT)
    text(s, 11.7, 7.03, 1.03, 0.3, f"{n} / {N_SLIDES}", size=10, color=MUT, align=PP_ALIGN.RIGHT)
    if refs: text(s, 0.6, 6.62, 12.1, 0.35, refs, size=10, color=MUT)
    return s


def caption(s, x, y, w, t, size=12): return text(s, x, y, w, 0.5, t, size=size, color=MUT)


def notes(s, t): s.notes_slide.notes_text_frame.text = t


# 1 ── Title
s = p.slides.add_slide(BL)
text(s, 0.7, 0.75, 12, 1.6, "Reading the Boss: Explicit Timing Inference Lets a Learned Agent Beat Unseen Souls-like Bosses", size=34, bold=True)
text(s, 0.7, 2.45, 6.0, 0.9, [[("Aryan Singh", {"bold": True})], "Cognitive AI · Final project · December 2026"], size=18, color=MUT, space=2)
rule(s, 0.7, 3.45, 5.6, VERM, 0.04)
text(s, 0.7, 3.65, 5.6, 2.8, [
    [("Question. ", {"bold": True}), "Can an agent built from cognitive-science ingredients beat a boss it has never seen, as people do after a few deaths? Which ingredient matters?"],
    [("Answer. ", {"bold": True}), "Explicitly inferring when each new boss's attacks land: 71% of fights won on 48 unseen bosses, and the trained policy depends on that one estimate."]],
    size=16, space=12)
w, h = img(s, "f_32.jpg", 6.75, 2.45, w=5.95)
caption(s, 6.75, 2.45 + h + 0.05, 5.95, "Our agent (small figure) against an unseen boss. SoulsSim fight replayed in a 3D Godot arena.")
notes(s, "(20 s) Souls-like games: every boss is new and survival is timing. People beat a new boss in a few deaths. We built an agent from course ideas and asked which idea carries the result. Short answer: explicit inference of when the hit lands.")

# 2 ── Problem
s = slide("Every boss is new, and surviving means predicting when its hit lands", 2,
          "SoulsGym: Schuck 2023 · DSLE: Gezgin et al. 2026 · Griffiths & Tenenbaum 2006, Psychological Science")
img(s, "fig_timeline.png", 0.6, 1.55, w=7.4)
text(s, 0.6, 3.55, 7.4, 3.0, [
    [("Setting. ", {"bold": True}), "SoulsSim: batched 1-vs-1 combat simulator, 30 Hz, 54 actions, 9k steps/s on 4 CPU cores. Bosses are procedurally generated programs b ~ p(b)."],
    [("Formalization. ", {"bold": True}), "A POMDP whose latent state includes b. The decisive latent is τ = (W − e) + H, the time until the current attack releases."],
    [("Test. ", {"bold": True}), "48 held-out bosses × 8 fights, difficulty 0.8. Prior agents on real Souls games train and test on one boss."],
    [("Assumptions. ", {"bold": True}), "Known generator; a move's wind-up is fixed and its release varies ±10%; move identity and segment are observed."]],
    size=15, space=9)
w, h = img(s, "f_8.jpg", 8.35, 1.6, w=4.38)
caption(s, 8.35, 1.6 + h + 0.03, 4.38, "Fight start: nothing is known about this boss.")
text(s, 8.35, 4.55, 4.38, 0.4, [[("Objective", {"bold": True})]], size=15)
img(s, "obj.png", 8.35, 5.0, w=3.9)
caption(s, 8.35, 5.75, 4.38, "Test bosses are disjoint from training bosses.", size=13)
notes(s, "(40 s) Formally a POMDP with the boss program as a hidden variable. Everything hinges on tau: wind-up minus elapsed time plus the delayed release. Assumptions on the slide; no commercial game was used.")

# 3 ── Method
s = slide("Approach: explicit within-fight inference feeds a fast learned policy", 3,
          "Griffiths & Tenenbaum 2006 · Allen, Smith & Tenenbaum 2020 (sample-simulate-update) · Lieder & Griffiths 2020 (resource rationality)")
img(s, "arch.png", 0.6, 1.5, w=8.0)
text(s, 8.85, 1.55, 3.9, 4.4, [
    [("1  Boss reader", {"bold": True, "color": VERM})], "Records each move's timing in this fight. After one sighting, the countdown to the hit is known (posterior collapses).",
    [("2  Bayesian predictor", {"bold": True, "color": VERM})], "Optimal prediction under a population prior, conditioned on time elapsed, for moves not yet seen.",
    [("3  Instinct", {"bold": True, "color": BLUE})], "GRU + PPO policy, acts every 0.1 s (0.02 ms per decision).",
    [("4  Planner", {"bold": True, "color": BLUE})], "Simulates 6 actions against 4 sampled bosses, only while a read attack is under way (6 ms)."],
    size=14, space=3)
img(s, "eq.png", 0.8, 5.55, w=7.6)
notes(s, "(40 s) Two explicit inference modules feed a fast policy. The prior prediction is Griffiths and Tenenbaum's optimal prediction given elapsed time; after one read the countdown is exact. The planner is sample-simulate-update over imagined bosses, gated for resource rationality.")

# 4 ── Main result
s = slide("The agent wins 71% of fights against bosses it has never seen", 4)
img(s, "fig_win.png", 0.6, 1.55, w=7.0)
fm_line = (f"Matched control (same extra training, no Bayesian input): {FM['win']*100:.0f}%." if FM else
           "Stage A = same agent after half the training, without the Bayesian input.")
caption(s, 0.6, 5.45, 7.0, ["48 held-out bosses × 8 fights, 95% bootstrap CIs over bosses. Median boss is beaten on the first fight. "
                           "Planner adds +0.07 over instinct (p = 0.16).", fm_line], size=13)
vid = os.path.join(D, "clip_win.mp4")
if os.path.exists(vid):
    s.shapes.add_movie(vid, Inches(7.95), Inches(1.65), Inches(4.78), Inches(2.69), poster_frame_image=os.path.join(D, "f_20.jpg"), mime_type="video/mp4")
else:
    img(s, "f_20.jpg", 7.95, 1.65, w=4.78)
caption(s, 7.95, 4.4, 4.78, "Video: a win against unseen boss 1002001 (planner active). Full clips: sim_final_b_1002001/3/6.mp4, shared with TAs.", size=12)
notes(s, "(35 s) 71 percent hybrid, 64 percent instinct alone, on bosses never seen in training. Play the clip. The jump from Stage A is training plus the new inputs; the next slide separates them.")

# 5 ── Ablations
s = slide("The policy's competence lives in one input: the reader's countdown", 5)
img(s, "fig_ablations.png", 0.6, 1.55, w=7.9)
text(s, 8.9, 1.6, 3.85, 4.9, [
    [("Remove the countdown: ", {"bold": True}), "63% → 0.5%. No fallback was learned."],
    [("Remove the Bayesian input, or add 0.5 s of noise to it: ", {"bold": True}), "no change. For a read move it duplicates the countdown."],
    [("Tell it a read move is unread: ", {"bold": True}), "24%. The policy uses its uncertainty as a confidence flag."],
    [("Correction. ", {"bold": True, "color": VERM}),
     (f"Our first headline credited the Bayesian prior. The matched control ({FM['win']*100:.0f}%) shows the gain was training." if FM else
      "Our first headline credited the Bayesian prior. The ablations show the 3% → 64% gain came from training; a matched control is confirming it.")]],
    size=15, space=12)
caption(s, 0.6, 5.85, 7.9, "Frozen final policy, instinct, 48 unseen bosses × 4 fights; inputs changed at test time only. Grey: significantly worse (permutation p < 10⁻⁴).", size=12)
notes(s, "(45 s) The key analysis. We change inputs of the trained network at test time. The countdown is everything. The Bayesian channel is redundant. This corrected our own first headline, which is worth saying out loud.")

# 6 ── Mechanism
s = slide("One look at a move predicts its hit within 47 ms, so the agent rolls through it", 6)
img(s, "fig_timing.png", 0.6, 1.6, w=6.6)
caption(s, 0.6, 4.85, 6.6, "Mean absolute error of time-to-hit predictions over all boss attacks in evaluation. The roll's invulnerability window is about 10 frames.", size=12)
w, h = img(s, "f_44.jpg", 7.6, 1.6, w=5.13)
text(s, 7.6, 1.6 + h + 0.1, 5.13, 1.8, [
    [("73% ", {"bold": True, "color": VERM, "size": 26}), ("of boss swings rolled through, 17% land (an earlier agent: 4% and 89%).", {})],
    [("0.27 s ", {"bold": True, "color": BLUE, "size": 26}), ("roll lead before the hit; human players in Elden Ring footage: 0.30 s.", {})]], size=15, space=6)
notes(s, "(30 s) Why it works: a single observation through the right model beats everything the network distilled about bosses in general, 1.4 frames versus 8. The result is human roll timing.")

# 7 ── Failures
s = slide("Where it fails: fast bosses beat it, and an LLM coach does not help", 7)
img(s, "fig_perboss.png", 0.8, 1.45, w=5.3)
img(s, "fig_coach.png", 7.15, 1.45, w=5.3)
caption(s, 0.6, 5.95, 5.75, "Error analysis over 10 boss properties: only wind-up speed survives Holm correction. Against bosses with mean wind-up < 0.8 s it wins 30% (others 74%).", size=12)
caption(s, 6.95, 5.95, 5.75, "Claude reads a text summary of each fight and sets four strategy knobs for the next. Advice was specific and sensible (144/144 valid) but cannot change reflexes.", size=12)
notes(s, "(35 s) Two failures. The agent loses to fast bosses: information is there, latency is not. And an LLM coach between deaths, which is where people reflect, did not help: minus 0.01, p equals 1.")

# 8 ── Human gap
s = slide("Gap to humans: human dodge timing, but no learning from death to death", 8,
          "Human statistics measured from Elden Ring boss-fight footage; agent statistics from a per-swing audit on held-out bosses.")
img(s, "human.png", 0.6, 1.55, w=7.4)
text(s, 8.35, 1.6, 4.4, 4.8, [
    [("Matches humans", {"bold": True, "color": GREEN})], "Roll lead 0.27–0.30 s (humans 0.30 s).",
    [("Too safe", {"bold": True, "color": VERM})], "Rolls 0.89 per boss strike (humans 0.49); attacks in 6–12% of openings (humans 61%).",
    [("No learning across deaths", {"bold": True, "color": VERM})], "Win rate flat over 8 fights against a boss (slope +0.006/fight, p = 0.50); people improve every attempt.",
    [("Reward shaping toward punishing backfired", {"bold": True, "color": VERM})], "56% wins, no more punishing."], size=14, space=4)
notes(s, "(30 s) It dodges like a person and plays like a very cautious one. The biggest gap is that all its adaptation happens inside one fight.")

# 9 ── Takeaways
s = slide("Takeaways", 9, "Code, logs, checkpoints: github.com/heyaryansingh/cog-ai-souls · Paper (NeurIPS format) and videos shared with this deck")
text(s, 0.6, 1.6, 12.1, 4.6, [
    [("1   ", {"bold": True, "color": VERM}), ("Explicit within-fight inference of when the hit lands ", {"bold": True}), "lets a learned agent beat 71% of fights against unseen bosses."],
    [("2   ", {"bold": True, "color": VERM}), ("Test-time ablations locate competence in one input. ", {"bold": True}), "They also overturned our first headline; run them before claiming a component matters."],
    [("3   ", {"bold": True, "color": VERM}), ("The missing human ingredient is learning between deaths. ", {"bold": True}), "Strategy knobs from an LLM coach do not supply it; a persistent boss model that feeds the policy might."],
    [("Limitations  ", {"bold": True, "color": MUT}), ("Simulator only (no unlicensed games); deterministic wind-ups and observed move identity; one training seed per stage.", {"color": MUT})]],
    size=20, space=22)
notes(s, "(15 s) Three points. Thank you. Likely questions: why not an LLM in the loop (latency, 0.02 ms vs seconds); why a simulator (unlimited held-out bosses, licensing).")
p.save(OUT); print("wrote", OUT)
