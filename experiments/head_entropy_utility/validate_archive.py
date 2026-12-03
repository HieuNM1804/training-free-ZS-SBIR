from pathlib import Path
import hashlib,json,os,sys,zipfile
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'head-entropy-utility-v1';B=P/'baseline-k8-sum-branch/package'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def state(pid):
 p=Path('/proc')/str(pid)/'stat'
 return p.read_text().split(') ',1)[1].split()[0] if p.exists() else 'missing'

@torch.inference_mode()
def main():
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
 status=json.loads((O/'pipeline.json').read_text());assert status['phase']=='complete';assert state(status['pid']) in ['Z','missing']
 source=Path(status['source']);sys.path.insert(0,str(B));sys.path.insert(0,str(source));os.environ['SBIR_DATA_ROOT']=str(P)
 from native_posterior import NativePosterior
 from vector_query import vector_query
 from original_data import load_split
 from diagnostics import per_query_metrics
 bank=torch.load(B/'raw-text-bank.pt',map_location='cuda',weights_only=True)
 base=NativePosterior(torch.load(B/'constants.pt',map_location='cuda',weights_only=True),bank['source'],100.)
 from attention_audit import audit
 attention_checks=audit(O,B,P)
 from head_statistics import analyze
 entropy_statistics=analyze(O)
 reports={};checks={}
 for split in ['sketchy_1','sketchy_2','tuberlin']:
  r=json.loads((O/(split+'.json')).read_text());reports[split]=r
  for name,h in r['source_sha256'].items():assert sha(source/name)==h
  rp=Path(r['raw_remote']['path']);assert sha(rp)==r['raw_remote']['sha256']
  raw=torch.load(rp,map_location='cpu',weights_only=True);e=torch.load(O/(split+'-evidence.pt'),map_location='cpu',weights_only=True)
  original=raw['features']['native'].cuda();errors={}
  for name,feature in raw['features'].items():
   values,ids=(normalize(feature.cuda().double(),dim=-1)@bank['source'].double().T).topk(8,-1)
   weights=(100*values).softmax(-1);dense=torch.zeros(len(original),601,device='cuda',dtype=torch.float64).scatter_(1,ids,weights)
   query=base(original) if name=='native' else vector_query(base,original,dense)
   assert torch.equal(ids.cpu(),e['selection'][name]['ids']) and torch.equal(weights.cpu(),e['selection'][name]['weights'])
   errors[name+'_query']=float((query.cpu()-raw['queries'][name]).abs().max())
  _,gallery,ql,gl,_=load_split(split);labels=ql[e['indices']];assert torch.equal(labels,e['labels'])
  for name in raw['queries']:
   ap,precision,_,_=per_query_metrics()(raw['queries'][name].cuda(),gallery,labels,gl,split)
   errors[name+'_AP']=float((ap.cpu()-e['results'][name]['ap']).abs().max())
   errors[name+'_precision']=float((precision.cpu()-e['results'][name]['precision']).abs().max())
  assert max(errors.values())==0.,errors
  checks[split]=errors;print('VERIFIED',split,json.dumps(errors),flush=True)
  del raw,e,gallery
 summary=dict(id='head-entropy-utility-v1',status='complete',pipeline_pid=status['pid'],process_state=state(status['pid']),
  results=reports,verified=checks,attention_verified=attention_checks,entropy_statistics=entropy_statistics,gate_passed=all(r['gate_passed'] for r in reports.values()),
  diagnostic_only=True,full_benchmark=False,
  limits='All12 final head deletions are diagnostic only. Entropy predicts utility only if independently evaluated native losses support it. No head-count or layer tuning and no claimed DIH-CLIP reproduction.')
 (O/'compact-summary.json').write_text(json.dumps(summary,indent=2))
 files={str(p.relative_to(P)):p.read_bytes() for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and
  (p.suffix in ['.json','.py','.log'] or p.name.endswith('-evidence.pt'))}
 archive=O/'evidence.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for name,data in files.items():z.writestr(name,data)
  z.writestr('manifest.json',json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in files.items()}))
 print('ARCHIVE',json.dumps(dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,members=len(files))),flush=True)

if __name__=='__main__':main()
