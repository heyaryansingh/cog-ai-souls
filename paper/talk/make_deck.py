"""5-minute research talk (.pptx; imports into Google Slides). Animated GIF clips play in both PowerPoint and Google Slides.
Run: python paper/talk/make_deck.py   (figures: make_talk_figs.py, arch2.tex; optional final_m.json for the matched control)"""
import json, os, sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from PIL import Image

D = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(D, "SoulsSim_talk.pptx")
FM = json.load(open(os.path.join(D, "final_m.json"))) if os.path.exists(os.path.join(D, "final_m.json")) else None
INK, MUT, LIGHT, VERM, BLUE = (RGBColor.from_string(c) for c in ["1A1A1A", "5F6368", "D9D9D9", "D55E00", "0072B2"])
p = Presentation(); p.slide_width, p.slide_height = Inches(13.333), Inches(7.5); BL = p.slide_layouts[6]
N = 9


def text(s, x, y, w, h, paras, size=20, color=INK, bold=False, align=PP_ALIGN.LEFT, space=8, anchor=MSO_ANCHOR.TOP):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.02)
    for i, para in enumerate(paras if isinstance(paras, list) else [paras]):
        pa = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); pa.alignment = align; pa.space_after = Pt(space)
        for seg in (para if isinstance(para, list) else [para]):
            t, st = (seg, {}) if isinstance(seg, str) else seg
            r = pa.add_run(); r.text = t; f = r.font; f.name = "Arial"; f.size = Pt(st.get("size", size)); f.bold = st.get("bold", bold)
            f.color.rgb = st.get("color", color)
    return tb


def img(s, name, x, y, w=None, h=None):
    path = os.path.join(D, name); W_, H_ = Image.open(path).size
    if w and not h: h = w * H_ / W_
    if h and not w: w = h * W_ / H_
    s.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h)); return w, h


def rule(s, x, y, w, color=LIGHT, hgt=0.012):
    r = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(hgt)); r.fill.solid(); r.fill.fore_color.rgb = color; r.line.fill.background()


def slide(title, n, foot=None):
    s = p.slides.add_slide(BL)
    text(s, 0.6, 0.3, 12.1, 0.95, title, size=30, bold=True, anchor=MSO_ANCHOR.BOTTOM)
    rule(s, 0.6, 1.3, 12.13)
    text(s, 11.7, 7.0, 1.03, 0.3, f"{n} / {N}", size=11, color=MUT, align=PP_ALIGN.RIGHT)
    if foot: text(s, 0.6, 7.0, 10.8, 0.3, foot, size=11, color=MUT)
    return s


def cap(s, x, y, w, t, size=15, color=MUT, align=PP_ALIGN.LEFT): return text(s, x, y, w, 0.5, t, size=size, color=color, align=align)


def notes(s, t): s.notes_slide.notes_text_frame.text = t


# 1 Title
s = p.slides.add_slide(BL)
text(s, 0.7, 0.8, 12, 1.7, "Reading the Boss: Explicit Timing Inference Lets a Learned Agent Beat Unseen Souls-like Bosses", size=36, bold=True)
text(s, 0.7, 2.7, 5.4, 0.9, [[("Aryan Singh", {"bold": True})], "Cognitive AI · Final project · Dec 2026"], size=20, color=MUT, space=2)
rule(s, 0.7, 3.85, 1.2, VERM, 0.05)
text(s, 0.7, 4.05, 5.2, 1.5, [[("71%", {"bold": True, "color": VERM, "size": 44})], "of fights won against bosses it has never seen"], size=20, space=2)
w, h = img(s, "gif_title.gif", 6.3, 2.7, w=6.43)
cap(s, 6.3, 2.75 + h, 6.43, "The agent (small figure) fighting an unseen boss.", size=13)
notes(s, "(20 s) Souls-like games: every boss is new, and you survive by timing. People beat a new boss in a few deaths. We built an agent from cognitive-science ideas and asked which idea carries the result.")

# 2 Problem
s = slide("Every boss is new: survival means predicting when the hit lands", 2, "Problem formalized as a POMDP with a hidden boss program; full statement and assumptions in the paper (§4.1).")
img(s, "fig_timeline.png", 0.6, 1.55, w=7.3)
text(s, 0.6, 3.7, 7.2, 2.2, ["SoulsSim: 1-vs-1 combat, procedurally generated bosses",
                             "Hidden: each boss's move timings",
                             "Test: 48 bosses never seen in training, 8 fights each"], size=20, space=12)
img(s, "obj.png", 0.7, 5.75, w=4.6)
w, h = img(s, "gif_dodge.gif", 8.25, 1.6, w=4.48)
cap(s, 8.25, 1.65 + h, 4.48, "Reading a wind-up and rolling through the hit.", size=13)
notes(s, "(35 s) Formally a POMDP whose hidden state includes the boss program. The key hidden quantity is tau, the time until the hit. Goal: maximize wins on held-out bosses.")

# 3 Method
s = slide("Method: infer the boss explicitly, then act fast", 3, "Griffiths & Tenenbaum 2006 (optimal prediction) · Allen et al. 2020 (sample, simulate, update) · Lieder & Griffiths 2020 (resource rationality)")
img(s, "arch2.png", 1.25, 1.5, w=10.8)
notes(s, "(40 s) Left: explicit inference. The reader remembers how long each of this boss's moves takes; after one sighting it gives the exact countdown to the hit. Unseen moves get the optimal prediction under a population prior. Right: a fast GRU policy acts every 0.1 s; a planner imagines four versions of this boss, but only while a known attack is coming.")

# 4 Result
s = slide("71% of fights won against bosses never seen in training", 4, "48 held-out bosses × 8 fights, difficulty 0.8; bars: 95% bootstrap CIs over bosses.")
img(s, "fig_win.png", 0.6, 1.6, w=7.2)
w, h = img(s, "gif_win.gif", 8.15, 1.7, w=4.58)
cap(s, 8.15, 1.75 + h, 4.58, "Winning against an unseen boss on the first try.", size=13)
cap(s, 8.15, 4.6, 4.58, ["Median boss: beaten on the first fight", "Planner adds +7 points (n.s.)"], size=18, color=INK)
notes(s, "(35 s) 71 percent with the planner, 64 percent with the policy alone. The policy after half the training wins 3 percent. Next slide: what the trained agent actually relies on.")

# 5 Ablation
s = slide("One input carries the agent: the reader's countdown", 5, "Inputs removed from the frozen agent at test time; 48 bosses × 4 fights; permutation test over bosses.")
img(s, "fig_ablations.png", 0.6, 1.6, w=7.5)
corr = (f"Matched control without it: {FM['win']*100:.0f}%" if FM else "The earlier 3% → 64% jump was training, not the prior")
text(s, 8.6, 1.9, 4.1, 4.5, [[("Countdown removed", {"bold": True})], ("63% → 0.5%", {"color": VERM, "size": 28, "bold": True}),
                             [("Bayesian input removed", {"bold": True})], ("no change", {"color": BLUE, "size": 28, "bold": True}),
                             [("So", {"bold": True})], corr], size=19, space=6)
notes(s, "(45 s) We remove inputs from the trained network at test time. Remove the reader's countdown and it never wins. Remove the Bayesian prior input, or add half a second of noise to it, and nothing changes. This corrected our own first headline.")

# 6 Mechanism
s = slide("Seeing a move once predicts its hit within 47 ms", 6, "Mean absolute error over all boss attacks in evaluation; roll invulnerability lasts about 330 ms.")
img(s, "fig_timing.png", 0.6, 1.6, w=7.3)
text(s, 8.4, 1.9, 4.3, 3.8, [("73%", {"color": VERM, "size": 44, "bold": True}), "of boss attacks rolled through",
                             ("17%", {"color": INK, "size": 44, "bold": True}), "land (earlier agent: 89%)"], size=20, space=4)
notes(s, "(30 s) Why it works: one observation through the right model beats everything the network distilled about bosses in general.")

# 7 Failures
s = slide("Failures: fast bosses win, and an LLM coach does not help", 7)
img(s, "fig_fast.png", 1.0, 1.5, w=4.9)
img(s, "fig_coach.png", 7.3, 1.5, w=4.9)
cap(s, 0.7, 6.4, 5.9, "Only boss speed predicts losses (ρ = 0.67, p = 2·10⁻⁷).", size=15)
cap(s, 7.0, 6.4, 5.9, "Claude reads each fight, retunes the agent: −0.01, p = 1.0.", size=15)
notes(s, "(35 s) The agent loses to fast bosses: the information is there, but the time to act is not. An LLM coach between deaths gave sensible advice but no gain: strategy knobs can't teach reflexes.")

# 8 Human gap
s = slide("Versus humans: same dodge timing, far more cautious, no learning between deaths", 8, "Human statistics measured from Elden Ring boss-fight footage.")
img(s, "fig_human.png", 0.9, 1.6, w=11.5)
cap(s, 0.9, 6.25, 11.5, "Win rate stays flat across 8 fights against a boss (slope +0.006 per fight, p = 0.5). People improve every attempt.", size=18, color=INK)
notes(s, "(30 s) It dodges like a person and plays like a very cautious one. The biggest gap: all of its adaptation happens inside a single fight.")

# 9 Takeaways
s = slide("Takeaways", 9, "Code and paper: github.com/heyaryansingh/cog-ai-souls · Simulator only; no commercial game was used.")
text(s, 0.6, 1.8, 12.1, 4.5, [
    [("1   ", {"bold": True, "color": VERM}), "Explicit timing inference beats unseen bosses: 71%"],
    [("2   ", {"bold": True, "color": VERM}), "Ablate the trained agent before crediting a component"],
    [("3   ", {"bold": True, "color": VERM}), "Missing human piece: learning between deaths"]], size=28, space=30)
notes(s, "(15 s) Thank you. Likely questions: why no LLM in the control loop (seconds vs 0.1 s); why a simulator (unlimited unseen bosses; licensing).")
p.save(OUT); print("wrote", OUT, os.path.getsize(OUT) // 1e6, "MB")
