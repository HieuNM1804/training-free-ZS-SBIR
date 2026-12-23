from pathlib import Path
import sys,time,json,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank/splice-sbir-transfer')
@torch.inference_mode()
def run(rank):
 torch.set_num_threads(1);torch.manual_seed(42)
 D=torch.load(P/'full-photo.pt',weights_only=True).cuda();D=normalize(D-D.mean(0),dim=1)
 parts=[torch.load(P.parent/'sketchy'/f'tu-photo-{i}.pt',weights_only=True)[1] for i in range(4)]
 g=torch.cat(parts).cuda();v=normalize(g[:256]-g.mean(0),dim=1);rows=[]
 for rho in ((5.,1.) if rank==0 else (.25,.1)):
  factor=torch.linalg.cholesky(torch.eye(512,device='cuda')+(2/rho)*(D.T@D));z=torch.zeros(len(v),len(D),device='cuda');u=torch.zeros_like(z);started=time.monotonic()
  for step in range(1000):
   old=z;base=z-u;residual=v-base@D;x=base+(2/rho)*(torch.cholesky_solve(residual.T,factor).T@D.T)
   z=(x+u-.1/rho).clamp_min(0);u=u+x-z
   if step%20==19:
    gradient=2*(z@D-v)@D.T+.1;kkt=max(float(gradient.clamp(max=0).abs().max()),float((z*gradient).abs().max()))
    primal=float((x-z).norm(dim=1).max());dual=float((rho*(z-old)).norm(dim=1).max())
    if kkt<2e-5 and primal<1e-4 and dual<1e-4:break
  torch.cuda.synchronize();objective=((z@D-v).square().sum(1)+.1*z.sum(1));torch.save(dict(weights=z.cpu(),objective=objective.cpu()),P/f'rho-{rho}.pt')
  row=dict(rho=rho,steps=step+1,seconds=time.monotonic()-started,kkt=kkt,primal=primal,dual=dual,objective_mean=float(objective.mean()));rows.append(row);print(row,flush=True)
 (P/f'rho-{rank}.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':run(int(sys.argv[1]))
