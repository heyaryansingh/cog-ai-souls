"""Speaker notes in talk order. Each entry: (what to say, what is on screen). The spoken part of the 12 main
slides is ~4:30 at 2.5 words/s; the on-screen part is a guide to the figure and is not read aloud."""
NOTES = [
# 1 title
("In souls-like games such as Elden Ring, every boss is new, and you survive by timing your dodges. People beat a new boss within a few deaths. My question: can an agent built from cognitive-science ideas beat bosses it has never seen, and which ingredient matters?",
 "Clip: the final agent (the small figure) fighting a boss it never saw in training. Headline number on the left: 71% of fights won."),
# 2 formulation
("I treat each boss as a hidden program. For the agent, a fight is a partially observable Markov decision process (POMDP): it sees the boss's body but not its program. The key hidden number is tau, the time until the current swing lands. I assume each move's wind-up has a fixed length and you can see which move is starting, so seeing a move once tells you its timing.",
 "Top: the formal problem. Timeline: the boss's swing phases; tau = time until the hit. Right: assumptions A1 to A5. Bottom: test set = 48 unseen bosses x 8 fights."),
# 3 SoulsSim
("To test this I built SoulsSim, my own simulator. It generates a new boss every episode, so test bosses are truly unseen, and runs about 9,000 steps a second on a laptop. Each boss has six moves with their own wind-up, delay and reach. The agent picks from 54 actions ten times a second. Here it reads a wind-up and dodges.",
 "Left: histograms of wind-up, delay and recovery across the 48 test bosses. Right: clips of the agent dodging and winning (video replayed in the Godot engine; no commercial game was used)."),
# 4 overview
("The agent has two halves. On the left, explicit inference: a reader remembers how long each move's wind-up took and turns that into a countdown to the hit. For unseen moves it uses a prior over typical timings. On the right, control: a fast policy network acts ten times a second. A planner, which tests actions on imagined versions of this boss, runs only when a known attack is coming, since it is expensive.",
 "Diagram: game state -> boss reader (+ population prior) -> countdown -> policy network -> action. Planner (top) is used only during known attacks."),
# 5 one sighting
("For an unseen move, the agent makes the optimal prediction under the prior, as Griffiths and Tenenbaum showed people do: given the wind-up has lasted this long, how much longer? That is the wide blue curve. After one sighting the prediction collapses to an exact countdown, in orange. The bars show the payoff: the countdown is accurate to 1.4 frames, about 47 milliseconds; the network's own estimate is off by 8.",
 "Equations: prior prediction (top), posterior after one sighting (bottom). Curve: predicted time to hit vs. elapsed wind-up, unseen (blue) vs. seen (orange). Bars: mean error in frames; 1 frame = 33 ms."),
# 6 policy
("The policy is a small recurrent network. It takes 58 numbers per step: game state plus the reader's outputs. A multilayer perceptron (MLP) encodes them, a gated recurrent unit (GRU) remembers the fight, and two heads score actions and estimate value. It has 0.75 million parameters, trained with proximal policy optimization (PPO), a reinforcement learning method, for about four hours on a laptop processor.",
 "Diagram: inputs (game state 49 + reader 7 + Bayesian 2) -> encoder -> GRU memory -> policy and value heads. Grey boxes: auxiliary heads used only in training."),
# 7 results
("On 48 unseen bosses, eight fights each, the agent wins 71 percent of fights with the planner and 64 percent without it. Most bosses fall on the first attempt. The planner's extra 7 points are not significant, but it adds 19 points to a weaker, earlier policy.",
 "Left bars: win rate by agent (hybrid = policy + planner; instinct = policy alone; matched control; Stage A = first training stage). Right: win rate per fight number against the same boss."),
# 8 ablation
("Which part carries this? I freeze the trained network and delete one input at a time. Remove the reader's countdown and wins fall from 63 percent to half a percent. Remove the Bayesian prediction, or add noise to it, and nothing changes, because for seen moves it repeats the countdown. A control trained without that input wins 57 percent, so it helps a little in training only.",
 "Left: win rate of the frozen policy with each input removed (dot = mean, line = 95% interval). Right: win rate as noise is added to the Bayesian prediction; flat. 'Correction': the jump from 3% to 64% came mostly from more training."),
# 9 failure
("Where does it fail? Of ten boss properties, only wind-up length predicts losses. Against bosses with average wind-ups under 0.8 seconds it wins 30 percent, versus 74 for the rest. So it has the information; fast bosses leave too little time, since it decides ten times a second with a 0.2 second input lag.",
 "Left: each dot is a boss; win rate vs. mean wind-up in seconds; orange = averages by quarter. Right: what happened on each boss swing (hit, rolled through, blocked, out of reach)."),
# 10 deaths
("Does it learn across deaths, like people? Yes, but only once. By the end of fight one, almost every swing comes from a move already read. Keeping those beliefs into the next fight adds 10 points over resetting them. Then it goes flat: nothing is left to infer. A small per-boss policy adjustment, trained between deaths, adds about 4 more.",
 "Left: share of boss swings already read, within fights 1, 2, 3. Right: win rate by fight; grey = beliefs reset each fight, blue = beliefs kept, dotted = plus the per-boss policy adjustment."),
# 11 coach + humans
("I also tried reflective learning: a large language model (LLM) coach, Claude, read each fight and adjusted four strategy settings. Its advice was sensible but did not help. Against human Elden Ring footage, the agent rolls with human timing, about 0.3 seconds before the hit, but rolls far more often and rarely punishes openings.",
 "Left: win rate by fight with no coach, a rule-based coach and the LLM coach. Right: agent / human ratio on a log scale for each behaviour; 0 = same as humans."),
# 12 conclusions
("Four conclusions. Explicit inference about the opponent beats what the network learns alone. Redundant inference is ignored. Planning helps most when the policy cannot yet use the belief. And inferring the boss is not learning to fight it: people keep improving after their beliefs settle; this agent does not. Thank you.",
 "Four numbered conclusions, each with its supporting number in grey."),
# backup
("Backup slides for questions.", ""),
("Q: What is in a boss? Six moves, each with a wind-up, an optional delayed release, reach and damage, chained into combos of up to four moves.", "Boss generator ranges, agent body timings, observation groups."),
("Q: What exactly does the agent see? 49 numbers of raw game state plus 9 from the reader. No timings: those are hidden and must be inferred. True time to hit at this step is 17.1 frames.", "The 58-number input at one real step, with values."),
("Q: How is the countdown computed? Wind-up length stored when the move was first seen, minus elapsed frames, plus the shortest delay seen. Here 16.2 vs. true 17.1 frames, a 28 ms error, inside the roll's protected window.", "What the agent infers, from which signal, and how."),
("Q: How does the planner work? It samples 4 possible bosses from the reader, simulates 6 candidate actions one second ahead, and takes the best. It costs 260 times a policy decision, so it only runs when a known attack is coming.", "Planner equation and cost per decision."),
("Q: Do outcomes vary by boss? They are bimodal: 21 of 48 bosses are beaten in all 8 fights, 4 never.", "Per-boss win distribution and table."),
("Q: How long did training take? About 2 hours per stage on 3-4 processor cores; difficulty rose to 0.8 at about 13 million steps.", "Training curves."),
("Q: Are the differences significant? Paired over bosses: final vs. first stage p < 0.0001; final vs. matched control p = 0.035; planner vs. none p = 0.16, not significant.", "Statistical tests."),
("Q: What did the LLM coach do? It read a text summary of each fight and set four settings in JSON. All 144 answers were valid; no gain over no coach.", "Coach interface."),
("Q: How is this different from prior work? Unseen opponents, explicit Bayesian timing inference, planning, a real-time policy and a human comparison together.", "Related work."),
]
