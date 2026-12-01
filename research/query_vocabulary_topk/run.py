from pathlib import Path
import sys,json,time,hashlib
import torch
P=Path('/kaggle/working/clip-rank');O=P/'query-vocabulary-topk'
sys.path.insert(0,str(P/'contour-occupancy'))
import data
KS=[16,64,256,1024,4096]
@torch.inference_mode()
def main(split,mode):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
 data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 paths,ql,q=data.load('sketch',classes);gps,gl,g=data.load('photo',classes)
 selected=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)['selected']
 labels=ql[selected];q=q.cuda();g=g.cuda()
 if mode=='original':q=q[:,:1,:]
 tag=split+'-'+mode
 ref=torch.load(P/'target-vocabulary-full'/(split+'.pt'),weights_only=True)
 assert torch.equal(ql,ref['query_labels']) and torch.equal(gl,ref['gallery_labels'])
 db=torch.load(P/'public-vocabulary-control/drawing-bank.pt',weights_only=True)
 pb=torch.load(P/'public-vocabulary-control/photo-bank.pt',weights_only=True)
 assert db['words']==pb['words'];words=db['words'];V=len(words)
 reports={};saved={'selected':selected,'query_labels':labels,'gallery_labels':gl};base=None
 def record(name,scores,seconds):
  nonlocal base
  cut=200 if split=='sketchy_2' else len(g);pk=200 if split=='sketchy_2' else 100
  rank=scores.argsort(1,descending=True)[:,:cut].cpu();hit=(gl[rank]==labels[:,None]).float()
  ap=(hit.cumsum(1)/torch.arange(1,cut+1)*hit).sum(1)/hit.sum(1).clamp_min(1);pr=hit[:,:pk].mean(1)
  levels=torch.linspace(.75,-.75,cut);ordered=torch.stack((levels,(1-levels.square()).sqrt()),1);unit=torch.tensor([[1.,0.]])
  err=0.
  for i,r in enumerate(rank):
   ca,cp,_,_=data._retrieval_metrics(unit,ordered,labels[i:i+1],gl[r],split)
   err=max(err,abs(float(ca)-float(ap[i])),abs(float(cp)-float(pr[i])))
  assert err<2e-6
  if base is None:base=ap
  saved[name+'_ap']=ap;saved[name+'_precision']=pr
  reports[name]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'delta_601':float((ap-base).mean()*100),'score_seconds':seconds,'canonical_max_error':err}
  if name=='baseline601' and mode=='flip':
   e=float((ap-ref['baseline_ap'][selected]).abs().max());reports[name]['archive_max_error']=e;assert e<2e-6,e
  (O/(tag+'-progress.json')).write_text(json.dumps(reports,indent=2));print(split,name,json.dumps(reports[name]),flush=True)
 native={r:torch.load(P/(r+'.pt'),weights_only=True).cuda() for r in ('drawing','photo')}
 qp=(100*q@native['drawing'].T).softmax(-1).mean(1)[selected];gp=(100*g@native['photo'].T).softmax(-1)
 torch.cuda.synchronize();t=time.perf_counter();s=qp@gp.T;torch.cuda.synchronize();record('baseline601',s,time.perf_counter()-t)
 del qp,gp,native,s
 qlog=(100*q@db['bank'].cuda().T)[selected];del q
 glog=100*g@pb['bank'].cuda().T
 qp=qlog.softmax(-1).mean(1)
 torch.cuda.synchronize();t=time.perf_counter();s=qp@glog.softmax(-1).T;torch.cuda.synchronize();record('public_full',s,time.perf_counter()-t);del s
 indices=qp.topk(max(KS),dim=1).indices;saved['top_indices']=indices.cpu()
 coverage={};lookup={w:i for i,w in enumerate(words)}
 classids=torch.tensor([lookup.get(c.lower().replace('_',' ').replace('-',' '),-1) for c in classes])
 for k in KS:
  scores=torch.empty((len(selected),len(g)),device='cuda');torch.cuda.synchronize();t=time.perf_counter()
  for i in range(len(selected)):
   ids=indices[i,:k];a=qlog[i,:,ids].softmax(-1).mean(0);b=glog[:,ids].softmax(-1)
   scores[i]=b@a
   if i%128==0:print('PROGRESS',split,k,i,flush=True)
  torch.cuda.synchronize();elapsed=time.perf_counter()-t
  coverage[str(k)]=float((indices[:,:k].cpu()==classids[labels,None]).any(1).float().mean()*100)
  record('top'+str(k),scores,elapsed);del scores,b
 saved['words']=words;torch.save(saved,O/(tag+'.pt'))
 result={'split':split,'mode':mode,'queries':len(selected),'gallery':len(g),'vocabulary':V,'reports':reports,'exact_class_name_in_topk_percent':coverage,'class_names_absent':[c for c,j in zip(classes,classids) if j<0],'seconds':time.time()-start,'training':False,'gradients':False,'instance_labels_in_ranking':False,'selection':'mean original/flip posterior over full public vocabulary; select k; renormalize each view and each photo on same k; mean query views; dot','query_paths_sha256':hashlib.sha256(json.dumps(paths).encode()).hexdigest(),'gallery_paths_sha256':hashlib.sha256(json.dumps(gps).encode()).hexdigest()}
 (O/(tag+'.json')).write_text(json.dumps(result,indent=2));print('DONE',split,flush=True)
if __name__=='__main__':
 for s in sys.argv[1:]:
  for mode in ['original','flip']:main(s,mode)
