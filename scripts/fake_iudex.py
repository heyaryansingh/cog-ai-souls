"""End-to-end test of realgame/soulsgym_agent.py on a SoulsGym-shaped stand-in built from our arena (BOSS=...)."""
import os, sys, types
sys.path.insert(0, "/home/user/cog-ai-souls"); os.chdir("/home/user/cog-ai-souls")
exec(open("scripts/arena3d_margit.py").read().split('if __name__ == "__main__"')[0].replace("os.path.dirname(os.path.abspath(__file__))", '"scripts"'))
from realgame.fake_soulsgym import FakeIudex
from realgame.soulsgym_agent import play
fk = FakeIudex(lambda k: Arena3D(spec(), U, clips(), seed=8 + k, player_strike=pstrike()))
args = types.SimpleNamespace(episodes=int(os.environ.get("N", 3)), scout=int(os.environ.get("SCOUT", 1000)), K=8, H=45,
                             model=os.environ.get("MODEL", ""), resume=False, log=os.environ.get("LOG", "/dev/null"))
play(fk, fk, args)
