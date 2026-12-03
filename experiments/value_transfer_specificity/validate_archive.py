from pathlib import Path
import hashlib,json,os,sys,zipfile
import torch
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'value-transfer-specificity-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
@torch.inference_mode()
def main():
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 status=json.loads((O/'pipeline.json').read_text());assert status['phase']=='complete'
 p=Path('/proc')/str(status['pid'])/'stat';assert not p.exists() or p.read_text().split(') ',1)[1].split()[0]=='Z'
 sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
 from native_clip import build_model
 from original_data import load_split
 from native_posterior import NativePosterior
 from vector_query import vector_query
 from analysis import posterior
 from diagnostics import per_query_metrics
 from independent import feature,verify_donors
 ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
 model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
 bank=torch.load(B/'raw-text-bank.pt',map_location='cuda',weights_only=True)
 base=NativePosterior(torch.load(B/'constants.pt',map_location='cuda',weights_only=True),bank['source'],100.)
 checks={};reports={}
 for split in ['sketchy_1','sketchy_2']:
  e=torch.load(O/(split+'-evidence.pt'),weights_only=True)
  paired=torch.load(P/'paired-reference-semantics-v1'/(split+'-evidence.pt'),weights_only=True)
  sibling=torch.load(P/'sibling-state-interchange-v1'/(split+'-evidence.pt'),weights_only=True)
  verify_donors(paired,sibling,e['donors']);positions=e['positions'];states=e['states'];errors={}
  _,gallery,_,gl,_=load_split(split)
  for column,name in enumerate(['native','same_source','same_class','cross_class']):
   pieces=[]
   for lo in range(0,len(positions),16):
    ix=positions[lo:lo+16]
    pieces.append(feature(model.visual,states[:,ix[:,0]].cuda(),states[:,ix[:,column]].cuda()).cpu())
   errors[name+'_feature']=float((torch.cat(pieces)-e['features'][name]).abs().max())
   dense,ids,_=posterior(e['features'][name].cuda(),bank['source'])
   q=vector_query(base,e['original'].cuda(),dense);assert torch.equal(q.cpu(),e['queries'][name])
   assert torch.equal(ids.cpu(),e['selection'][name])
   for i,excluded in enumerate(e['exclusions']):
    assert torch.equal(excluded,paired['paired'][e['donors'][i]].unique(sorted=True))
    keep=torch.ones(len(gallery),dtype=torch.bool);keep[excluded]=False
    ap,pr,_,_=per_query_metrics()(q[i:i+1],gallery[keep.cuda()],e['labels'][i:i+1],gl[keep],split)
    assert torch.equal(ap.cpu(),e['results'][name]['ap'][i:i+1])
    assert torch.equal(pr.cpu(),e['results'][name]['precision'][i:i+1])
  assert max(errors.values())<2e-6,errors
  checks[split]=errors;reports[split]=json.loads((O/(split+'.json')).read_text());print('VERIFIED',split,errors,flush=True)
  rawpath=O/(split+'-evidence.pt');e.pop('states')
  e['raw_sha256']=sha(rawpath);torch.save(e,O/(split+'-compact.pt'))
 summary=dict(id='value-transfer-specificity-v1',status='verified',results=reports,verified=checks,
  diagnostic_only=True,deployable=False,full_benchmark=False,
  limitation='Privileged donor transfer cannot establish that correct information was recoverable from the recipient alone. Cross-class donor adoption measures semantic replacement.')
 (O/'compact-summary.json').write_text(json.dumps(summary,indent=2))
 source=Path(status['source'])
 files=list(O.glob('*.json'))+list(O.glob('*.log'))+list(O.glob('*-compact.pt'))+[p for p in source.rglob('*') if p.is_file() and '__pycache__' not in str(p)]
 archive=O/'evidence.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,str(p.relative_to(O)))
  z.writestr('manifest.json',json.dumps({str(p.relative_to(O)):sha(p) for p in files},indent=2))
 print('ARCHIVE',json.dumps(dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,members=len(files)+1)),flush=True)

if __name__=='__main__':main()
