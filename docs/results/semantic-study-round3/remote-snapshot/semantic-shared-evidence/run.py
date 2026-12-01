from pathlib import Path
import sys,json,time,hashlib
import torch
import torch.nn.functional as F
P=Path('/kaggle/working/clip-rank');O=P/'semantic-shared-evidence'
sys.path.insert(0,str(P/'contour-occupancy'))
import data
@torch.inference_mode()
def main(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 classes=json.loads((P/'sketchy/classes.json').read_text())[split];data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 paths,ql,q=data.load('sketch',classes);gps,gl,g=data.load('photo',classes);q=q[:,0].cuda();g=g.cuda()
 d=torch.load(P/'drawing.pt',weights_only=True).cuda();p=torch.load(P/'photo.pt',weights_only=True).cuda()
 a=(100*q@d.T).softmax(-1);b=(100*g@p.T).softmax(-1)
 banks=torch.load(P/'semantic-target-retrieval/banks.pt',weights_only=True);words=banks['words']
 names=[c.lower().replace('_',' ').replace('-',' ') for c in classes]
 ids=[words.index(c) for c in names];aug=list(range(601))+[i for i in ids if i>=601]
 methods={'dot':(a,b,'dot')}
 for label,idx in [('original',list(range(601))),('augmented',aug),('closed',ids)]:
  db=banks['drawing'][0,idx].cuda();pb=banks['photo'][0,idx].cuda()
  qa=(100*q@db.T).softmax(-1);gb=(100*g@pb.T).softmax(-1)
  for operation in ['dot','power2','power4','max_product','max_min','intersection']:
   methods[label+'_'+operation]=(qa,gb,operation)
 def score(x,y,operation):
  if operation=='dot':return x@y.T
  if operation=='power2':return x.square()@y.square().T
  if operation=='power4':return x.pow(4)@y.pow(4).T
  if operation=='intersection':return -torch.cdist(x,y,p=1)
  result=[]
  for z in x.split(4):
   pair=z[:,None,:]*y[None,:,:] if operation=='max_product' else torch.minimum(z[:,None,:],y[None,:,:])
   result.append(pair.amax(-1))
  return torch.cat(result)
 ref=torch.load(P/'original-only-baseline'/(split+'.pt'),weights_only=True);assert torch.equal(ql,ref['query_labels']) and torch.equal(gl,ref['gallery_labels'])
 saved={};reports={};cut=200 if split=='sketchy_2' else len(g);pk=200 if split=='sketchy_2' else 100
 levels=torch.linspace(.75,-.75,cut);ordered=torch.stack((levels,(1-levels.square()).sqrt()),1);unit=torch.tensor([[1.,0.]])
 for name,(x,y,operation) in methods.items():
  start=time.time();aps=[];ps=[];err=0.
  for lo in range(0,len(x),128):
   rank=score(x[lo:lo+128],y,operation).argsort(1,descending=True)[:,:cut].cpu();hit=(gl[rank]==ql[lo:lo+len(rank),None]).float()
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
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'vocabulary_sizes':{'original':601,'augmented':len(aug),'closed':len(ids)},'target_names':names,'instance_labels_in_ranking':False,'views':'original','training':False,'gradients':False,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:main(split)
