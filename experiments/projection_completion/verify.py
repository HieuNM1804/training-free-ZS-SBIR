"""Verify saved projection pilot without rerunning image extraction or selecting parameters."""
from pathlib import Path
import hashlib, json, os, sys, torch
from torch.nn.functional import normalize, cosine_similarity
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'projection-completion-v1'
S=O/'source-1040';sys.path[:0]=[str(S),str(B)];os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split
from native_posterior import NativePosterior
from projection_geometry import Completion
from ablation_protocol import protocol


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


@torch.inference_mode()
def main():
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
 reports={}
 for split in ['sketchy_1','sketchy_2','tuberlin']:
  report=json.loads((O/(split+'.json')).read_text())
  for name,h in report['source_sha256'].items():assert sha(S/name)==h
  raw_path=O/(split+'-raw.pt');assert sha(raw_path)==report['raw_remote']['sha256']
  raw=torch.load(raw_path,weights_only=True,map_location='cuda')
  evidence=torch.load(O/(split+'-evidence.pt'),weights_only=True,map_location='cpu')
  cached=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True,map_location='cpu')
  assert raw['query_paths']==cached['paths']==evidence['paths']
  q,g,ql,gl,coverage=load_split(split);ql=ql[evidence['indices']]
  assert coverage==report['coverage'] and protocol()==report['protocol']
  bridge=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),
                         torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')['source'],100.)
  text=bridge(cached['native'].cuda());geometry=Completion(raw['projector'])
  assert torch.equal(geometry.null,raw['null_basis']) and torch.equal(geometry.inverse,raw['inverse'])
  queries,stats,_=geometry(raw['query_hidden'],text);gallery=geometry.gallery(raw['gallery_hidden'])
  conditions=dict(native_posterior512=(text,g),native_visual512=(cached['native'].cuda(),g))
  conditions.update({k:(v,gallery['null' if k=='null_only' else 'full']) for k,v in queries.items()})
  selected=list(range(0,1024,31));checks={}
  for name,(query,candidates) in conditions.items():
   errors=[]
   for i in selected:
    cosine=cosine_similarity(query[i,None],candidates).cpu()
    scores=((cosine+1)*.5).clamp(torch.finfo(cosine.dtype).eps,1.)
    target=gl.eq(ql[i]);mk=200 if split=='sketchy_2' else len(g);pk=200 if split=='sketchy_2' else 100
    order=scores.topk(mk,sorted=True).indices
    relevant=target[order];positions=torch.nonzero(relevant).flatten()+1
    ap=(torch.arange(1,len(positions)+1).double()/positions).mean() if len(positions) else torch.tensor(0.)
    precision=target[scores.topk(pk,sorted=True).indices].double().mean()
    errors.append([abs(float(ap)-float(evidence['results'][name]['ap'][i])),
                   abs(float(precision)-float(evidence['results'][name]['precision'][i]))])
   checks[name]=dict(max_ap_error=max(v[0] for v in errors),max_precision_error=max(v[1] for v in errors),queries_checked=len(selected))
   assert checks[name]['max_ap_error']<1e-6 and checks[name]['max_precision_error']<1e-6,(name,checks[name])
   row=next(r for r in report['results'] if r['condition']==name)
   assert float(evidence['results'][name]['ap'].mean())==row['mAP']
   assert float(evidence['results'][name]['precision'].mean())==row['precision']
  for name,v in stats.items():assert torch.equal(v.cpu(),evidence['statistics'][name])
  h=raw['query_hidden'].double();gh=raw['gallery_hidden'].double();p=raw['projector'];inv=raw['inverse'];n=raw['null_basis']
  target=(h@p).norm(dim=-1,keepdim=True)*normalize(text.double(),dim=-1)
  row=target@inv;null=(h@n)@n.T
  # Orthogonal components expand the complete cosine numerator without a second encoder.
  explicit=(row[:17]@gh[:29].T+null[:17]@gh[:29].T)/((row[:17]+null[:17]).norm(dim=-1)[:,None]*gh[:29].norm(dim=-1)[None])
  direct=normalize(row[:17]+null[:17],dim=-1)@normalize(gh[:29],dim=-1).T
  identity_error=float((explicit-direct).abs().max());assert identity_error<1e-12
  native_ref={'sketchy_1':.6575173139572144,'sketchy_2':.6716510653495789,'tuberlin':.6681676506996155}[split]
  assert report['results'][0]['mAP']==native_ref
  reports[split]=dict(metric_checks=checks,score_expansion_error=identity_error,
   native_reference_exact=True,all_summary_metrics_replayed=True,source_and_raw_hashes_verified=True,
   statistics_replayed_exactly=True,scope='Independent rank AP/precision for34 fixed queries per arm; all1024 stored AP/P means and statistics verified. No claim of independent full-pilot metric replay.')
  print('VERIFIED',split,json.dumps(reports[split]),flush=True)
 output=dict(reports=reports,training=False,gradients=False,source_sha256=sha(Path(__file__)),full_benchmark=False)
 (O/'verification.json').write_text(json.dumps(output,indent=2))


if __name__=='__main__':main()
