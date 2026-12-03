"""Python client for the Godot souls arena (godot_arena/): launches Godot headless and talks JSON over TCP."""
import json, os, socket, subprocess, time

GODOT = os.environ.get("GODOT_BIN", "/tmp/claude-0/-home-user/6cc5a81c-ef61-58a1-9717-ae3548be89e0/scratchpad/engines/Godot_v4.3-stable_linux.x86_64")
PROJECT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.environ.get("ARENA_PROJECT", "godot_arena"))   # ARENA_PROJECT=godot_arena2: humanoid souls arena (v2)
N_BTN = 6
NONE, ROLL, LIGHT, GUARD, HEAL, HEAVY = range(6)


class GodotArena:
    def __init__(self, port=11008, movie=None, seed=0, launch=True, boss=1, blend=0, render=False):
        self.port = port; self.proc = None
        if launch:
            if render and not movie:      # rendered frames (for vision data via shot()), no movie file
                cmd = ["xvfb-run", "-a", "-s", "-screen 0 1280x720x24", GODOT, "--path", PROJECT, "--rendering-driver", "opengl3",
                       "--resolution", "960x540", "--", f"port={port}", "mode=movie", f"seed={seed}", f"boss={boss}", f"blend={blend}",
                       f"tlimit={os.environ.get('ARENA_TLIMIT', 240)}", f"emb={os.environ.get('ARENA_EMB', 'knight')}", f"var={os.environ.get('ARENA_VAR', 0)}", f"bug={os.environ.get('ARENA_BUG', '')}"]
            elif movie:
                cmd = ["xvfb-run", "-a", "-s", "-screen 0 1280x720x24", GODOT, "--path", PROJECT, "--rendering-driver", "opengl3",
                       "--write-movie", movie, "--fixed-fps", "30", "--resolution", "960x540", "--", f"port={port}", "mode=movie", f"seed={seed}", f"boss={boss}", f"blend={blend}", f"tlimit={os.environ.get('ARENA_TLIMIT', 240)}", f"emb={os.environ.get('ARENA_EMB', 'knight')}", f"var={os.environ.get('ARENA_VAR', 0)}", f"bug={os.environ.get('ARENA_BUG', '')}"]
            else:
                cmd = [GODOT, "--headless", "--path", PROJECT, "--", f"port={port}", "mode=train", f"seed={seed}", f"boss={boss}", f"blend={blend}", f"tlimit={os.environ.get('ARENA_TLIMIT', 240)}", f"emb={os.environ.get('ARENA_EMB', 'knight')}", f"var={os.environ.get('ARENA_VAR', 0)}", f"bug={os.environ.get('ARENA_BUG', '')}"]
            self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(600):
            try:
                self.sock = socket.create_connection(("127.0.0.1", port)); break
            except OSError:
                time.sleep(0.1)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.f = self.sock.makefile("r")

    def _rpc(self, msg):
        self.sock.sendall((json.dumps(msg) + "\n").encode())
        return json.loads(self.f.readline())

    def shot(self, path, w=320, h=180):
        """Movie mode only: save the current rendered frame and return projected boxes (boss, player, boss weapon)."""
        return self._rpc({"cmd": "shot", "path": path, "w": w, "h": h})

    def reset(self, seed=0, var=None):
        m = {"cmd": "reset", "seed": seed}
        if var is None and os.environ.get("ARENA_VARMIX") == "1":     # H28: a fresh boss variant every fight
            var = 100 + (seed * 7919) % 100000                         # variants 1-99 are held out for testing
            if 9000 <= var < 10000: var += 1000                        # 9000-9999 are reserved for special tests
            if os.environ.get("ARENA_WIDE") == "1": var += 200000     # H31d: wide speed range (x0.6-1.5)
        if var is not None: m["var"] = int(var)
        o = self._rpc(m)
        if o.get("var_err"): raise ValueError(f"arena: {o['var_err']}")      # never fall back to the base boss silently
        return o

    def step(self, a, n=1):
        return self._rpc({"cmd": "step", "a": int(a), "n": int(n)})

    def close(self):
        try:
            self.sock.sendall(b'{"cmd":"quit"}\n')
        except OSError:
            pass
        if self.proc:
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
