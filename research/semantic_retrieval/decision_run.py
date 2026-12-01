from pathlib import Path
import sys,json,time,hashlib
import torch
import torch.nn.functional as F
P=Path('/kaggle/working/clip-rank');O=P/'semantic-decision-retrieval'
sys.path.insert(0,str(P/'contour-occupancy'))
import data
@torch.inference_mode()
def main(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 classes=json.loads((P/'sketchy/classes.json').read_text())[split];data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 paths,ql,q=data.load('sketch',classes);gps,gl,g=data.load('photo',classes);q=q[:,0].cuda();g=g.cuda()
 d=torch.load(P/'drawing.pt',weights_only=True).cuda();p=torch.load(P/'photo.pt',weights_only=True).cuda()
 a=(100*q@d.T).softmax(-1);b=(100*g@p.T).softmax(-1)
 qlog=q@d.T;glog=g@p.T
 methods={'dot':(a,b),'query_hard_concept':(F.one_hot(a.argmax(1),601).float(),b),'gallery_hard_concept':(a,F.one_hot(b.argmax(1),601).float())}
 for qs,gs in [(50,100),(100,50),(200,100),(100,200),(200,200),(400,100),(100,400),(400,400)]:
  methods['scale_'+str(qs)+'_'+str(gs)]=((qs*qlog).softmax(-1),(gs*glog).softmax(-1))
 # Retain full-gallery evidence when selecting query concepts: no query-dependent photo normalization.
 for k in [1,4,16,64]:
  values,ids=a.topk(k,dim=1);sparse=torch.zeros_like(a).scatter_(1,ids,values)
  methods['query_top'+str(k)+'_global_gallery']=(sparse,b)
 ref=torch.load(P/'original-only-baseline'/(split+'.pt'),weights_only=True);assert torch.equal(ql,ref['query_labels']) and torch.equal(gl,ref['gallery_labels'])
 saved={};reports={};cut=200 if split=='sketchy_2' else len(g);pk=200 if split=='sketchy_2' else 100
 levels=torch.linspace(.75,-.75,cut);ordered=torch.stack((levels,(1-levels.square()).sqrt()),1);unit=torch.tensor([[1.,0.]])
 for name,(x,y) in methods.items():
  start=time.time();aps=[];ps=[];err=0.
  for lo in range(0,len(x),128):
   rank=(x[lo:lo+128]@y.T).argsort(1,descending=True)[:,:cut].cpu();hit=(gl[rank]==ql[lo:lo+len(rank),None]).float()
   ap=(hit.cumsum(1)/torch.arange(1,cut+1)*hit).sum(1)/hit.sum(1).clamp_min(1);pr=hit[:,:pk].mean(1)
   ca,cp,_,_=data._retrieval_metrics(unit,ordered,ql[lo:lo+1],gl[rank[0]],split);err=max(err,abs(float(ca)-float(ap[0])),abs(float(cp)-float(pr[0])))
   aps.append(ap);ps.append(pr)
  ap=torch.cat(aps);pr=torch.cat(ps);assert err<2e-6
  if name=='dot':assert float((ap-ref['ap']).abs().max())<2e-6
  saved[name+'_ap']=ap;saved[name+'_precision']=pr
  reports[name]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'delta_baseline':float((ap-ref['ap']).mean()*100),'canonical_max_error':err,'seconds':time.time()-start}
  print(split,name,json.dumps(reports[name]),flush=True)
  (O/(split+'-progress.json')).write_text(json.dumps(reports,indent=2))
 torch.save({'query_labels':ql,'gallery_labels':gl,**saved},O/(split+'.pt'))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'vocabulary':601,'views':'original','training':False,'gradients':False,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:main(split)
