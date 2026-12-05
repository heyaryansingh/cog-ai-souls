# Engine 4: Cat's Godot 4 modular souls-like template (public domain)

Upstream: github.com/catprisbrey/Cats-Godot4-Modular-Souls-like-Template (CC0). We add one autoload, `rl_bridge.gd`:

1. Copy `rl_bridge.gd` into the template project and append to `project.godot`:
   `[autoload]` / `RLBridge="*res://rl_bridge.gd"`. Import once with `godot --headless --import`.
2. Launch: `godot --headless --fixed-fps 60 --path <project> -- rl=1 port=N [ehp=..] [ecd=..] [php=..]`.
   Knobs: enemy health multiplier, enemy attack-cooldown multiplier, player health multiplier.
3. Protocol: JSON lines over TCP. `{"cmd":"reset","seed":k}` reloads the level, keeps one enemy, puts the player 4 m from it
   and locks on. `{"cmd":"step","mx","my","btn","n"}` holds the stick, presses one button (light, heavy, evade, guard (held), heal)
   and waits n physics frames. Replies carry positions, yaws, health, player/enemy state, `done`, `win`, `lost`.

`cats_env.py` is the Python client; Godot is killed with its Python parent (prctl PDEATHSIG) so no orphan holds a port.

Bridge fixes for running several copies at once: wait for the new scene after reload; find the player by its group;
if the enemy node vanishes without dying (the level rebuilding it under load), re-acquire the nearest enemy instead of
reporting a win. Before this fix about 60% of "wins" for a random policy were fake (the enemy had vanished).
