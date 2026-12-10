"""Speaker notes in talk order (12 main slides, ~4:30 spoken at 2.5 words/s, then backup). Imported by make_deck.py."""
NOTES = [
# 1 title
"In souls-like games every boss is new, and surviving is about timing. People beat a new boss within a few deaths. I asked whether an agent built from cognitive-science ideas can beat bosses it has never seen, and which ingredient actually matters.",
# 2 formulation
"Each boss is a hidden program, so a fight is a partially observable problem. The quantity that matters most is tau, the time until the current swing lands. We assume each move's wind-up is fixed and the move is recognisable, so one sighting tells you that move's timing. We test on 48 bosses never seen in training, 8 fights each.",
# 3 SoulsSim
"SoulsSim is my own simulator. It generates a fresh boss every episode, so test bosses are truly unseen, and it runs about 9,000 steps a second on a laptop CPU. The clips show the final agent reading a wind-up and rolling through the strike.",
# 4 overview
"The agent has two halves. On the left, explicit inference: a reader remembers how long each move's wind-up took and turns that into a countdown to the hit. On the right, a fast learned policy acts ten times a second. A planner that imagines possible bosses is called only when a known attack is coming.",
# 5 one sighting
"For a move it has not seen, the agent uses optimal prediction under a prior, as in Griffiths and Tenenbaum: expected remaining wind-up given how long it has lasted. After one sighting the prediction collapses to an exact countdown. Its error is 1.4 frames; the network's own learned estimate is off by 8.",
# 6 policy
"The policy is a small recurrent network: 58 inputs, an encoder, a GRU that remembers the fight, and policy and value heads. 0.75 million parameters, trained with PPO on four CPU threads, in two stages of about two hours each.",
# 7 results
"On 48 unseen bosses, the agent wins 71 percent of fights with the planner and 64 percent without it. The median boss falls on the very first attempt. The planner's gain on the final policy is not significant.",
# 8 ablation
"The key test: delete inputs from the frozen network. Remove the reader's countdown and wins fall from 63 percent to half a percent. Remove the Bayesian prediction, or add noise to it, and nothing changes. So my first story, that the prior was decisive, was wrong: a matched control shows most of the gain came from training.",
# 9 failure
"Where does it fail? Fast bosses. Out of ten boss properties, only wind-up length predicts losses: under 0.8 seconds the agent wins 30 percent, versus 74. The information is there; the time to act on it is not.",
# 10 deaths
"Does it learn across deaths? Yes, once. Keeping its beliefs between fights adds 10 points over resetting them. Then it stops, because after one fight every move has been read. A small per-boss policy tweak trained between deaths adds about 4 more.",
# 11 coach + humans
"I also gave it an LLM coach, Claude, which read each fight and retuned the agent between deaths. The advice was sensible but did not help. Compared with human footage, the agent dodges with human timing but rolls far more and rarely punishes.",
# 12 conclusions
"Four conclusions. Explicit inference beats what the network learns on its own. Redundant inference gets ignored. Planning helps most when the policy cannot yet use the belief. And inferring the boss is not learning to fight it: people keep improving after their beliefs settle, and this agent does not. Thank you.",
# backup
"Backup slides for questions.",
"Q: What is in a boss? Six moves, each with wind-up, optional delayed release, reach and damage, chained into combos. Histograms show the 48 test bosses.",
"Q: What exactly does the agent see? 49 numbers of raw game state plus 9 from the reader. No timings: those are hidden and must be inferred. True time to hit here is 17.1 frames.",
"Q: How is the countdown computed? Wind-up length stored at the first sighting, minus elapsed frames, plus the shortest delay seen. Here 16.2 vs. true 17.1 frames, a 28 ms error, inside the roll's invulnerability window.",
"Q: How does the planner work? It samples 4 possible bosses from the reader, simulates 6 candidate actions one second ahead, and takes the best. It costs 260 times a policy decision, so it only runs when a read attack is coming.",
"Q: Do outcomes vary by boss? Bimodal: 21 of 48 bosses are beaten in all 8 fights, 4 never. Later first wins are chance, not improvement.",
"Q: How long did training take? About 2 hours per stage on 3-4 CPU threads; the curriculum raised difficulty to 0.8 at about 13M steps.",
"Q: Are the differences significant? Paired over bosses: final vs. Stage A p < 1e-4; final vs. matched control p = 0.035; planner vs. none p = 0.16, not significant.",
"Q: What did the LLM coach do? It read a text summary of each fight and set four knobs in JSON. All 144 answers were valid; no gain over no coach.",
"Q: How is this different from prior work? Unseen opponents, explicit Bayesian timing inference, planning, a real-time policy and a human comparison together.",
]
