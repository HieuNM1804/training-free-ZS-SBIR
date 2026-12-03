from pathlib import Path
import hashlib,json,os,sys,time
import torch
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'public-cone-intercept-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split
from native_posterior import NativePosterior
from vector_query import vector_query
from analysis import posterior
from diagnostics import per_query_metrics
from projected import build
from threadpoolctl import threadpool_limits
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
@torch.inference_mode()
def main(split):
 start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 cfg=json.loads((B/'config.json').read_text());deps=json.loads((Path(__file__).parent/'dependencies.json').read_text())
 rolepath=P/'concept-roles-v1'/(split+'-evidence.pt');assert sha(rolepath)==deps['concept_roles'][split]
 roles=torch.load(rolepath,map_location='cpu',weights_only=True)
 cache=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),map_location='cpu',weights_only=True);assert roles['paths']==cache['paths']
 for name in ['constants.pt','raw-text-bank.pt','words.json']:assert sha(B/name)==cfg['assets'][name]
 bank=torch.load(B/'raw-text-bank.pt',map_location='cuda',weights_only=True)
 with threadpool_limits(limits=1):dense,selection,construction=build(cache['native'],bank['source'].cpu())
 checks=construction['errors'];original=cache['native'].cuda();queries={}
 base=NativePosterior(torch.load(B/'constants.pt',map_location='cuda',weights_only=True),bank['source'],100.)
 for name,p in dense.items():
  queries[name]=base(original) if name=='native' else vector_query(base,original,p.cuda())
 _,g,ql,gl,_=load_split(split);labels=ql[roles['indices']];covered=roles['truth']>=0
 metric=per_query_metrics();results={};rows={}
 for name,query in queries.items():
  ap,pr,mk,pk=metric(query,g,labels,gl,split);results[name]=dict(ap=ap.cpu(),precision=pr.cpu())
  delta=results[name]['ap']-results['native']['ap'];ids=selection[name]['ids']
  macro=float(torch.stack([delta.double()[labels==c].mean() for c in labels.unique()]).mean())
  rows[name]=dict(mAP=float(ap.mean()),precision=float(pr.mean()),delta=float(delta.mean()),class_macro_delta=macro,
   top1=float((ids[covered,0]==roles['truth'][covered]).double().mean()),
   top8=float((ids[covered]==roles['truth'][covered,None]).any(-1).double().mean()),
   positive_coverage=float(((ids[covered]==roles['truth'][covered,None])&(selection[name]['weights'][covered]>0)).any(-1).double().mean()),map_k=mk,p_k=pk)
  print('RESULT',split,name,json.dumps(rows[name]),flush=True)
 primary=rows['projected_pursuit_nnls']
 gate=primary['delta']>0 and primary['class_macro_delta']>0 and primary['positive_coverage']>rows['native']['positive_coverage'] and all(primary['mAP']>rows[c]['mAP'] for c in ['projected_fixed_nnls','projected_pursuit_posterior','projected_posterior'])
 torch.save(dict(results=results,selection=selection,construction=construction,labels=labels,truth=roles['truth'],
  indices=roles['indices'],paths=cache['paths']),O/(split+'-evidence.pt'))
 raw=O/(split+'-raw.pt');torch.save(dict(original=cache['native'],dense=dense,queries={k:v.cpu() for k,v in queries.items()}),raw)
 report=dict(id='public-cone-intercept-v1',split=split,results=rows,gate_passed=gate,checks=checks,
  queries=len(original),gallery=len(g),parameter_sha256=cfg['clip_parameter_sha256'],parameters_unchanged=True,
  raw_remote=dict(path=str(raw),sha256=sha(raw),bytes=raw.stat().st_size),
  source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},
  full_benchmark=False,diagnostic_only=True,inductive=True,training=False,gradients=False,seconds=time.time()-start)
 (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('COMPLETE',split,flush=True)

if __name__=='__main__':main(sys.argv[1])
