from pathlib import Path
import json,sys,torch,time
P=Path('/kaggle/working/clip-rank/splice-sbir-transfer');sys.path.insert(0,str(P))
from splice_woodbury import decompose
@torch.inference_mode()
def main():
 torch.set_num_threads(1);torch.manual_seed(42)
 d=torch.load(P/'full-photo.pt',weights_only=True).cuda();d=torch.nn.functional.normalize(d-d.mean(0),dim=1)
 g=torch.cat([torch.load(P.parent/'sketchy'/f'tu-photo-{i}.pt',weights_only=True)[1] for i in range(4)]).cuda();v=torch.nn.functional.normalize(g[:32]-g.mean(0),dim=1)
 actual,trace=decompose(v,d,.1);actual=actual.cuda();rho=5.;factor=torch.linalg.cholesky(torch.eye(512,device='cuda')+.4*(d.T@d));z=torch.zeros_like(actual);u=torch.zeros_like(z)
 for step in range(4000):
  base=z-u;x=base+.4*(torch.cholesky_solve((v-base@d).T,factor).T@d.T);z=(x+u-.02).clamp_min(0);u+=x-z
 def objective(w):return (w@d-v).square().sum(1)+.1*w.sum(1)
 gap=(objective(actual)-objective(z)).abs();cos=torch.nn.functional.cosine_similarity(actual@d,z@d,dim=1)
 report=dict(images=32,penalty=.1,reference_iterations=4000,objective_max_difference=float(gap.max()),reconstruction_min_cosine=float(cos.min()),coefficient_max_difference=float((actual-z).abs().max()),production_trace=trace)
 assert gap.max()<1e-4 and cos.min()>.9999,report
 (P/'precision-check.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
