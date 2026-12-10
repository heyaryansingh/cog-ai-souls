"""5-minute talk deck as .pptx (imports cleanly into Google Slides: Arial, plain text boxes, PNG figures)."""
import json, os, sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from PIL import Image

D = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(D, "SoulsSim_talk.pptx")
FM = json.load(open(os.path.join(D, "final_m.json"))) if os.path.exists(os.path.join(D, "final_m.json")) else None
LLM = json.load(open(os.path.join(D, "llm_line.json"))) if os.path.exists(os.path.join(D, "llm_line.json")) else None
INK, MUTED, EMBER, STEEL, PAPER, DARK = RGBColor(0x15, 0x17, 0x1D), RGBColor(0x4A, 0x4F, 0x5C), RGBColor(0xC8, 0x55, 0x1F), RGBColor(0x3F, 0x6F, 0xB0), RGBColor(0xF6, 0xF4, 0xEE), RGBColor(0x15, 0x17, 0x1D)
p = Presentation(); p.slide_width, p.slide_height = Inches(13.333), Inches(7.5); BL = p.slide_layouts[6]


def bg(s, c):
    f = s.background.fill; f.solid(); f.fore_color.rgb = c


def text(s, x, y, w, h, runs, size=20, color=INK, bold=False, align=PP_ALIGN.LEFT, font="Arial", space=6):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        pa = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); pa.alignment = align; pa.space_after = Pt(space)
        segs = para if isinstance(para, list) else [(para, {})]
        for seg in segs:
            t, st = (seg, {}) if isinstance(seg, str) else seg
            r = pa.add_run(); r.text = t; r.font.name = font; r.font.size = Pt(st.get("size", size)); r.font.bold = st.get("bold", bold)
            r.font.color.rgb = st.get("color", color); r.font.italic = st.get("italic", False)
    return tb


def img(s, name, x, y, w=None, h=None):
    path = os.path.join(D, name); W, H = Image.open(path).size
    if w and not h: h = w * H / W
    if h and not w: w = h * W / H
    s.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h)); return w, h


def head(s, eyebrow, title, dark=False):
    text(s, 0.7, 0.45, 12, 0.4, eyebrow.upper(), size=14, color=EMBER, bold=True)
    text(s, 0.7, 0.8, 12, 0.8, title, size=28, color=PAPER if dark else INK, bold=True)


def notes(s, t): s.notes_slide.notes_text_frame.text = t


# 1. Title + the one thing to remember
s = p.slides.add_slide(BL); bg(s, DARK)
text(s, 0.8, 0.9, 11.5, 0.4, "COGNITIVE AI FINAL PROJECT · ARYAN SINGH", size=14, color=RGBColor(0xF2, 0xB4, 0x8F), bold=True)
text(s, 0.8, 1.5, 11.8, 2.4, "Reading the boss: explicit timing inference lets an agent beat souls-like bosses it has never seen", size=40, color=PAPER, bold=True)
text(s, 0.8, 4.6, 11.5, 1.6, [[("The one thing to remember: ", {"bold": True, "color": RGBColor(0xF2, 0xB4, 0x8F)}),
                               ("the agent wins by reading each new boss's move timing during the fight. Remove the reader's countdown from the trained agent and it wins 0% of fights.", {"color": RGBColor(0xD9, 0xDC, 0xE3)})]], size=22)
notes(s, "Souls-like bosses: every boss is new, survival is timing. People beat a new boss in a few deaths. Question: can an agent built from course ideas beat bosses it has never seen, and which idea matters? One-line answer: explicit within-fight inference of when the hit lands.")

# 2. Problem formalization
s = p.slides.add_slide(BL); bg(s, PAPER); head(s, "Problem", "Beat a boss you have never seen")
img(s, "form.png", 0.8, 1.75, w=11.6)
text(s, 0.8, 2.9, 6.0, 3.6, [
    [("Input. ", {"bold": True}), "Positions, poses, HP, stamina every 0.1 s (SoulsSim, 30 Hz). 54 actions: 9 directions × {none, roll, light, guard, heal, heavy}."],
    [("Latent. ", {"bold": True}), "The boss program b: its moves, wind-up W and delayed release H for each move. Unknown at fight start."],
    [("Output. ", {"bold": True}), "An action each step; success = win on 48 held-out bosses, 8 fights each, difficulty 0.8."],
    [("Human yardstick. ", {"bold": True}), "Deaths before first win; play statistics from Elden Ring footage."]], size=17, color=MUTED)
text(s, 7.2, 2.9, 5.4, 3.6, [
    [("Assumptions", {"bold": True, "color": INK})],
    "Bosses come from a known generator (the population prior is available).",
    "A move's wind-up is fixed; its release varies about ±10%.",
    "The agent sees boss pose and segment timing, not the boss program.",
    "Simulator only: no commercial game was used."], size=16, color=MUTED)
notes(s, "Formally a POMDP whose hidden state includes the boss program. The key hidden quantity for survival is time-to-hit: wind-up minus elapsed time plus the delayed release. Assumptions listed on the right.")

# 3. Method
s = p.slides.add_slide(BL); bg(s, PAPER); head(s, "Method", "Explicit inference feeds a fast policy")
img(s, "arch.png", 2.15, 1.55, w=9.0)
img(s, "eq.png", 1.9, 5.55, w=9.5)
text(s, 0.8, 6.5, 11.8, 0.7, "Optimal prediction under a prior (Griffiths & Tenenbaum 2006): population prior from 4,096 bosses, sharpened by this boss's reads. Planner = sample, simulate, update (Allen et al. 2020) over 4 imagined bosses, only when a read move is under way (resource-rational gate).", size=14, color=MUTED)
notes(s, "Reader records each move's timings. Bayesian predictor gives expected time-to-hit and its SD: before a move is read, the conditional expectation under the population prior; after one read, a sharp countdown. Instinct is a GRU + PPO policy. Planner simulates the top 6 actions against 4 sampled bosses for 1 s, only when it is worth it.")

# 4. Main result
s = p.slides.add_slide(BL); bg(s, PAPER); head(s, "Main finding", "71% of fights won on unseen bosses")
img(s, "winrates.png", 0.7, 1.8, w=8.2)
text(s, 9.2, 2.0, 3.6, 4.8, [
    [("71%", {"size": 44, "bold": True, "color": EMBER})], "full agent (95% CI 61–81%)",
    [("64%", {"size": 44, "bold": True, "color": EMBER})], "instinct alone; median boss beaten on the first try",
    ([(f"{FM['win']*100:.0f}%", {"size": 44, "bold": True, "color": STEEL})] if FM else [("3%", {"size": 44, "bold": True, "color": STEEL})]),
    (f"matched training without the Bayesian input" if FM else "earlier checkpoint (40M fewer training steps)"),
    [("+0.07", {"size": 30, "bold": True, "color": MUTED})], "from the planner (not significant)"], size=15, color=MUTED, space=2)
notes(s, "48 held-out bosses, 8 fights each, bootstrap CIs over bosses. Stage A is the same agent after half the training; the jump from 3% to 64% is training plus the curriculum, and the next slide shows which input the trained agent actually relies on.")

# 5. Why it works
s = p.slides.add_slide(BL); bg(s, PAPER); head(s, "Why", "It wins by reading this boss, not by the prior")
img(s, "ablations.png", 2.0, 1.55, w=9.3)
text(s, 0.8, 6.1, 11.8, 1.0, "Inputs removed from the trained agent at test time. One read of a move predicts the hit within 1.4 frames (47 ms); the network's own estimate is off by 8. The separate Bayesian channel adds nothing: the reader's countdown already is the posterior for a read move.", size=17, color=MUTED)
notes(s, "This is the mechanism. Remove the reader's countdown and the agent never wins. Remove the extra Bayesian input and nothing changes; noise up to 16 frames on it changes nothing. But telling that input a read move is unread (prior mean, wide SD) cuts wins to 24%: the policy uses it as a confidence flag, and takes timing from the reader. The agent rolls through 73% of swings (earlier agent: 4%). Show sim_final_b_1002001.mp4 if time.")

# 6. Failures and the gap to humans
s = p.slides.add_slide(BL); bg(s, PAPER); head(s, "Failures", "Human dodge timing, but not human learning")
img(s, "human.png", 0.6, 2.1, w=7.8)
fl = [[("No learning between deaths. ", {"bold": True, "color": INK}), "Win rate is flat from fight 1 to fight 8; people improve every attempt."],
      [("Too safe. ", {"bold": True, "color": INK}), "Rolls 0.89 per strike (humans 0.49); attacks in 6–12% of openings (humans 61%)."],
      [("Shaping backfired. ", {"bold": True, "color": INK}), "Rewarding punishes lowered wins to 56% without more punishing."],
      [("Our first headline was wrong. ", {"bold": True, "color": INK}), "The Bayesian input looked decisive (3% to 64%); removing it from the trained agent changes nothing."]]
fl.append([("LLM coach between fights. ", {"bold": True, "color": INK}), LLM["text"] if LLM else "Claude reads each fight and sets strategy for the next: result pending."])
text(s, 8.6, 1.75, 4.4, 5.6, fl, size=14, color=MUTED, space=7)
notes(s, "Roll lead time matches humans (0.27 s vs 0.30 s). Everything else says the agent is a very safe player. The biggest gap from humans is that all its learning happens inside one fight.")

# 7. Takeaway
s = p.slides.add_slide(BL); bg(s, DARK)
text(s, 0.8, 0.9, 11.5, 0.4, "TAKEAWAY", size=14, color=RGBColor(0xF2, 0xB4, 0x8F), bold=True)
text(s, 0.8, 1.5, 11.8, 2.6, "Explicitly reading the boss during the fight, not more policy capacity or more planning, is what let the agent handle new bosses.", size=36, color=PAPER, bold=True)
text(s, 0.8, 4.4, 11.8, 2.2, ["Lesson: test your headline by removing inputs from the trained agent. Ours changed.", "Next: learn between deaths (carry the boss posterior across fights), teach openings from human footage, test the reader in licensed games.",
                              "Videos: sim_final_b_1002001 / 1002003 / 1002006.mp4 · Code: github.com/heyaryansingh/cog-ai-souls"], size=18, color=RGBColor(0xD9, 0xDC, 0xE3))
notes(s, "Close on the one message. Q&A: why no LLM in the loop (latency: 0.02 ms per decision vs hundreds of ms); LLM coach result; why a simulator (unlimited held-out bosses; no unlicensed games).")
p.save(OUT); print("wrote", OUT)
