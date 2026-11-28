# Running the agent on real Dark Souls III (SoulsGym)

Requires a licensed Steam copy of Dark Souls III (app 374320). SoulsGym ([github](https://github.com/amacati/SoulsGym),
MIT) reads and writes game memory, so the game must be played **offline**; follow SoulsGym's own ban-prevention
notes in its docs.

## One-time setup
1. Install Dark Souls III through Steam, latest patch.
2. Back up your saves first: copy `%APPDATA%\DarkSoulsIII` somewhere safe.
3. Start Steam, launch DS3, set the game to offline in the network settings, and make a **new character** used
   only for training (Knight class, as SoulsGym assumes). Reach the Cemetery of Ash bonfire (Iudex Gundyr is the
   first boss, a minute from the start).
4. Set the key bindings and graphics settings SoulsGym's docs list (soulsgym.readthedocs.io), so its key presses
   match the game's controls.
5. In this repo: `py -3.12 -m venv .venv-sg`, `.venv-sg\Scripts\pip install soulsgym numpy scipy gymnasium`.

## Run
With the character loaded at the Cemetery of Ash and the game window in front:

    .venv-sg\Scripts\python -m realgame.soulsgym_agent --scout 600 --episodes 50 --log results/iudex_run.jsonl

* `--scout 600`: one minute of random exploration first, so the agent sees Iudex's moves before fighting.
* The world model is saved after each episode (`checkpoints/iudex_wm.pkl`); `--resume` continues from it.
* `--speed 2` runs the game at 2x between decisions (SoulsGym recommends 1-3).
* The laptop must be left alone while it runs (the game window needs focus for key presses).

## What the agent sees
Only SoulsGym's memory observation at each 0.1 s step: player and boss position and facing, HP, stamina, the
boss's animation and how long it has been playing, the player's animation. It learns Iudex's moves, timings,
hitboxes and decision rules online from these (no labels, no simulator). Published baseline to beat: 45% wins
(SoulsGym's own agent).

## Tested without the game
`BOSS=margit ARENA_REAL=2 MARGIT_CAL=2 python scripts/fake_iudex.py` runs the same agent code against a stand-in
with SoulsGym's exact observation and action format built from our old arena.
