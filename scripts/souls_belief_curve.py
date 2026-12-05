import torch, sys; torch.set_num_threads(4)
from souls_sim.planner import Planner, sim_search
from souls_sim.sim import SoulsSim, nobs
net=Planner(nobs()); net.load_state_dict(torch.load('results/souls_sim/nowm_24M.pt')); net.eval()
for bel in [dict(sigma=s_) for s_ in map(float, sys.argv[1:])]:
    n=64; ids=torch.arange(10**6,10**6+n)
    sim=SoulsSim(n,seed=123,rules="v2",boss_seed=lambda m,it=iter([ids]):next(it,ids)[:m]); o=sim.obs(); hx=torch.zeros(n,256); fin=torch.zeros(n,dtype=torch.bool); w=0
    while not fin.all():
        with torch.no_grad(): l,hx2=net.belief(o,hx)
        a=sim_search(net,sim,torch.arange(n),o,hx,6,10,belief=bel); hx=hx2
        o,r,d,info=sim.step(a); w+=int((info['win']&~fin).sum()); fin|=d
    print(bel,'wins',w/n, flush=True)
