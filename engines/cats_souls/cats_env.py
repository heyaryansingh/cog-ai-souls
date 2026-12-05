"""Client for Cat's souls-like template RL bridge (engines/cats_souls/rl_bridge.gd)."""
import atexit, ctypes, json, os, signal, socket, subprocess, time


def _die_with_parent():   # Godot gets SIGKILL when the Python parent dies (no orphans holding ports)
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)
GODOT = os.environ.get("GODOT_BIN", "/tmp/claude-0/-home-user/6cc5a81c-ef61-58a1-9717-ae3548be89e0/scratchpad/engines/Godot_v4.3-stable_linux.x86_64")
PROJECT = os.environ.get("CATS_PROJECT", "/home/user/fruitiestpunch/cats-godot4-modular-souls-like-template")


class CatsGame:
    def __init__(s, port, knobs=""):
        mv = os.environ.get("CATS_MOVIE")   # record: windowed (needs a DISPLAY, e.g. Xvfb) and write every frame to this .avi
        view = ["--write-movie", mv, "--resolution", "960x540", "--rendering-driver", "opengl3"] if mv else ["--headless"]
        s.proc = subprocess.Popen([GODOT] + view + ["--fixed-fps", "60", "--path", PROJECT, "--", "rl=1", f"port={port}"] + [k for k in knobs.split("&") if k],
                                  stdout=subprocess.DEVNULL, stderr=open(f"/tmp/claude-0/-home-user/6cc5a81c-ef61-58a1-9717-ae3548be89e0/scratchpad/cats_{port}.err", "w"), preexec_fn=_die_with_parent)
        atexit.register(s.proc.kill)
        for _ in range(300):
            try: s.sock = socket.create_connection(("127.0.0.1", port), timeout=120); break
            except OSError: time.sleep(0.2)
        s.f = s.sock.makefile("r")

    def call(s, m):
        s.sock.sendall((json.dumps(m) + "\n").encode()); return json.loads(s.f.readline())

    def close(s):
        try: s.sock.sendall(b'{"cmd":"quit"}\n'); s.proc.wait(5)
        except Exception: s.proc.kill()
