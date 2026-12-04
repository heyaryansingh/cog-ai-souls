# Rotten Souls (engine 3)

Upstream: https://github.com/igorjohn/rotten-souls (MIT, by Igor John), a 3D browser souls-like (Three.js, Rapier).
The commit we patch is in `UPSTREAM_COMMIT`.

`rl_bridge.patch` adds a `?rl` URL mode for training:
- no free-running loop; the agent calls `window.__rl.reset()` and `window.__rl.step({mx, my, run, press}, n, render)`
- fixed 1/30 s ticks, rendering optional (about 190 agent steps/s headless with no rendering, 3 ticks per step)
- the stick is camera-relative and the player auto-locks onto the boss, so it is boss-relative, like our arena
- buttons: `dodge`, `light`, `heavy` (through the game's own input buffer)
- state: phase, player/boss positions, yaw, health, stamina, states, boss attack name and clip progress, damage window, telegraph
- hitstop is disabled in RL mode (it runs on wall-clock time)

Setup: clone upstream at that commit, `git apply rl_bridge.patch`, `pnpm install`, `pnpm exec vite --port 5173`, then open
`http://localhost:5173/?rl&mudo&baixo` in headless Chromium (Playwright).
