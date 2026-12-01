"""Restart-safe job queue for training runs: skips finished runs, resumes partial ones from their per-fight checkpoint
(--model SAVE --k0 n; scout semantics and fight seeds unchanged), resets partial runs that have no checkpoint.
usage: python scripts/queue.py JOBFILE [JOBFILE ...] --P 4"""
import re, os, sys, subprocess, concurrent.futures as cf

args = [a for a in sys.argv[1:] if not a.startswith("--P")]
P = int(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--P=")), 4))


def plan(line):
    line = line.strip()
    log = re.search(r"--log (\S+)", line).group(1); F = int(re.search(r"--fights (\d+)", line).group(1))
    m = re.search(r"--scout (\d+)", line); S = int(m.group(1)) if m else 3
    sv = re.search(r"--save (\S+)", line); sv = sv.group(1) if sv else None
    n = sum(1 for _ in open(log)) if os.path.exists(log) else 0
    if n >= F + S: return None
    if n == 0: return line
    if sv and os.path.exists(sv):
        cmd = re.sub(r"--fights \d+", f"--fights {F + S - n - S}", line)
        cmd = re.sub(r"--scout \d+", "", cmd)
        return cmd + f" --scout {S} --k0 {n} --model {sv}"
    os.remove(log); return line


jobs = []
for jf in args:
    for l in open(jf):
        if l.strip():
            c = plan(l)
            if c: jobs.append(c)
print(len(jobs), "jobs", flush=True)
with cf.ThreadPoolExecutor(P) as ex:
    list(ex.map(lambda c: subprocess.run(c + " > /dev/null 2>&1", shell=True, cwd="/home/user/cog-ai-souls"), jobs))
print("QUEUE_DONE", flush=True)
