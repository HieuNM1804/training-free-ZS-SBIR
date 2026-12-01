from pathlib import Path
import json,sys,time,hashlib
import torch
P=Path('/kaggle/working/clip-rank');O=P/'original-only-baseline'
sys.path.insert(0,str(P/'contour-occupancy'))
import data
@torch.inference_mode()
def main(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
 data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 paths,ql,q=data.load('sketch',classes);gpaths,gl,g=data.load('photo',classes)
 q=q[:,0,:].cuda();g=g.cuda()
 d=torch.load(P/'drawing.pt',weights_only=True).cuda();p=torch.load(P/'photo.pt',weights_only=True).cuda()
 assert len(d)==len(p)==601
 qp=(100*q@d.T).softmax(-1);gp=(100*g@p.T).softmax(-1)
 cut=200 if split=='sketchy_2' else len(g);pk=200 if split=='sketchy_2' else 100
 aps=[];prec=[];err=0.;levels=torch.linspace(.75,-.75,cut);ordered=torch.stack((levels,(1-levels.square()).sqrt()),1);unit=torch.tensor([[1.,0.]])
 for lo in range(0,len(q),128):
  rank=(qp[lo:lo+128]@gp.T).argsort(1,descending=True)[:,:cut].cpu()
  hit=(gl[rank]==ql[lo:lo+len(rank),None]).float()
  ap=(hit.cumsum(1)/torch.arange(1,cut+1)*hit).sum(1)/hit.sum(1).clamp_min(1);pr=hit[:,:pk].mean(1)
  # Independent canonical check on the first query of every batch; all queries enter reported AP.
  a,b,_,_=data._retrieval_metrics(unit,ordered,ql[lo:lo+1],gl[rank[0]],split)
  err=max(err,abs(float(a)-float(ap[0])),abs(float(b)-float(pr[0])))
  aps.append(ap);prec.append(pr)
 ap=torch.cat(aps);pr=torch.cat(prec);assert len(ap)==len(ql) and err<2e-6
 saved={'ap':ap,'precision':pr,'query_labels':ql,'gallery_labels':gl};torch.save(saved,O/(split+'.pt'))
 result={'split':split,'queries':len(q),'gallery':len(g),'vocabulary':601,'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'canonical_max_error':err,'canonical_checks':len(aps),'seconds':time.time()-start,'views':'original only','vocabulary_augmentation':False,'donor64':False,'reranking':False,'gradients':False,'training':False,'query_paths_sha256':hashlib.sha256(json.dumps(paths).encode()).hexdigest(),'gallery_paths_sha256':hashlib.sha256(json.dumps(gpaths).encode()).hexdigest(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
 (O/(split+'.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':
 for s in sys.argv[1:]:main(s)
