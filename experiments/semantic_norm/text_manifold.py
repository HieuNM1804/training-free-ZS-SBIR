"""Architecture-only norm recovery audit on the existing public text bank."""
from pathlib import Path
import hashlib,json,sys,time,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'text-norm-manifold-v1'
sys.path.insert(0,str(B));sys.path.append(str(P/'caption-counterfactual-source'))
from native_clip import build_model
from caption_encoder import CaptionEncoder,digest
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(x):
 x=x.double();return dict(mean=float(x.mean()),max=float(x.max()),min=float(x.min()),median=float(x.median()))

@torch.inference_mode()
def main():
 start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 O.mkdir(exist_ok=True)
 cfg=json.loads((B/'config.json').read_text())
 for n in ['words.json','raw-text-bank.pt']:assert sha(B/n)==cfg['assets'][n]
 dependencies=json.loads((Path(__file__).parent/'manifold-dependencies.json').read_text())
 for name,h in dependencies.items():assert sha(P/name)==h
 ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
 model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
 assert digest(model)==cfg['clip_parameter_sha256']
 encoder=CaptionEncoder(model);words=json.loads((B/'words.json').read_text())
 bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
 projection=model.text_projection.double();gamma=model.ln_final.weight.double();beta=model.ln_final.bias.double()
 singular=torch.linalg.svdvals(projection);tolerance=float(singular[0])*512*torch.finfo(torch.float64).eps
 rank=int((singular>tolerance).sum());assert rank==512 and bool((gamma!=0).all())
 a=torch.linalg.solve(projection,1/gamma);constant=(beta/gamma).sum()
 residual=float((projection@a-1/gamma).abs().max());assert residual<1e-10
 capture={}
 handle=model.ln_final.register_forward_pre_hook(lambda m,args:capture.update(x=args[0].detach()))
 observations={};summary={}
 for role,prompt in [('source','a sketch of a '),('target','a photo of a ')]:
  tokens=encoder.tokens([prompt+w+'.' for w in words]).cuda();values={};errors=[]
  for lo in range(0,601,128):
   ids=tokens[lo:lo+128];raw=model.encode_text(ids).float();rows=torch.arange(len(ids),device='cuda');eos=ids.argmax(-1)
   x=capture['x'][rows,eos].double();centered=x-x.mean(-1,keepdim=True)
   hidden=(centered/(centered.square().mean(-1,keepdim=True)+model.ln_final.eps).sqrt())*gamma+beta
   precise=hidden@projection;unit=normalize(precise,dim=-1);norm=precise.norm(dim=-1)
   actual_norm=raw.double().norm(dim=-1);actual_direction=normalize(raw.double(),dim=-1)
   archived=bank[role][lo:lo+len(ids)].double()
   denominator=unit@a;actual_denominator=actual_direction@a;archived_denominator=archived@a
   assert bool((denominator!=0).all()) and bool((actual_denominator!=0).all()) and bool((archived_denominator!=0).all())
   recovered=constant/denominator;actual_recovered=constant/actual_denominator;archived_recovered=constant/archived_denominator
   row=dict(norm=norm,actual_norm=actual_norm,recovered=recovered,actual_recovered=actual_recovered,archived_recovered=archived_recovered,
      affine_residual=(precise@a-constant).abs(),relative_error=(recovered-norm).abs()/norm,
      actual_relative_error=(actual_recovered-actual_norm).abs()/actual_norm,
      archived_relative_error=(archived_recovered-actual_norm).abs()/actual_norm,
      denominator=denominator,actual_denominator=actual_denominator,archived_denominator=archived_denominator,
      precise_vs_actual_direction=(unit-actual_direction).abs().max(-1).values)
   for k,v in row.items():values.setdefault(k,[]).append(v.cpu())
   errors.append(float((normalize(raw,dim=-1)-bank[role][lo:lo+len(ids)]).abs().max()))
  assert max(errors)==0
  values={k:torch.cat(v) for k,v in values.items()};observations[role]=values
  summary[role]={k:stats(v) for k,v in values.items()}
  summary[role]['native_bank_exact']=True
  summary[role]['all_recovered_positive']=all(bool((values[k]>0).all()) for k in ['recovered','actual_recovered','archived_recovered'])
  assert float(values['relative_error'].max())<1e-9
 handle.remove();assert encoder.truncated==0 and digest(model)==cfg['clip_parameter_sha256']
 assert not torch.is_grad_enabled() and all(p.grad is None and not p.requires_grad for p in model.parameters())
 report=dict(id='text-norm-manifold-v1',summary=summary,projector=dict(rank=rank,shape=list(projection.shape),condition=float(singular[0]/singular[-1]),
    singular_min=float(singular[-1]),singular_max=float(singular[0]),linear_solve_residual=residual),
    affine=dict(constant=float(constant),min_abs_gamma=float(gamma.abs().min()),normal_norm=float(a.norm()),epsilon=model.ln_final.eps),
    parameter_sha256=cfg['clip_parameter_sha256'],parameters_unchanged=True,training=False,gradients=False,images=False,inference_changed=False,
    dependencies=dependencies,source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},seconds=time.time()-start)
 (O/'summary.json').write_text(json.dumps(report,indent=2));torch.save(dict(observations=observations,normal=a.cpu(),constant=constant.cpu()),O/'evidence.pt')
 print('RESULT',json.dumps(report),flush=True);print('COMPLETE',flush=True)
if __name__=='__main__':main()
