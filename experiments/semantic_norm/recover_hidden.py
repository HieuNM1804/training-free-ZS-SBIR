"""Rebuild lost native hidden states using the exact archived extraction source."""
from pathlib import Path
import hashlib,importlib.util,json,os,sys,time,torch
P=Path('/kaggle/working/clip-rank');O=P/'projection-completion-v1';S=O/'source-1040'
sys.path.insert(0,str(S))
spec=importlib.util.spec_from_file_location('archived_projection_run',S/'run.py')
previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

@torch.inference_mode()
def main(split):
 start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 prior=json.loads((O/(split+'.json')).read_text())
 for name,h in prior['source_sha256'].items():assert sha(S/name)==h,name
 target=O/(split+'-raw.pt');assert not target.exists()
 cached=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True,map_location='cpu')
 gp,gn=previous.gallery_paths(split)
 ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
 model=previous.build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
 assert previous.digest(model)==prior['parameter_sha256']
 geometry=previous.Completion(model.visual.proj)
 qh,qcheck=previous.extract(model,cached['paths'],cached['native'],32,True,split,'sketch')
 gh,gcheck=previous.extract(model,gp,gn,128,False,split,'photo')
 assert previous.digest(model)==prior['parameter_sha256'] and all(p.grad is None and not p.requires_grad for p in model.parameters())
 torch.save(dict(query_hidden=qh,gallery_hidden=gh,query_paths=cached['paths'],gallery_paths=gp,
                 projector=geometry.p.cpu(),inverse=geometry.inverse.cpu(),null_basis=geometry.null.cpu()),target)
 actual=sha(target);exact=actual==prior['raw_remote']['sha256']
 row=dict(split=split,old_sha256=prior['raw_remote']['sha256'],new_sha256=actual,byte_exact=exact,
          sketch_checks=qcheck,photo_checks=gcheck,source_sha256=sha(Path(__file__)),seconds=time.time()-start)
 (P/'runtime-recovery'/(split+'-hidden-recovery.json')).write_text(json.dumps(row,indent=2))
 assert exact,row
 print('RECOVERED_HIDDEN',json.dumps(row),flush=True)

if __name__=='__main__':main(sys.argv[1])
