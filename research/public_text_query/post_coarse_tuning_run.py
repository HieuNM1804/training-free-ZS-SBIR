"""Authorized unseen hyperparameter tuning after fixing the public method."""
from pathlib import Path
import sys,json,torch,hashlib
from lean_index import LeanPublicIndex
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-post-coarse-tuning-v19'
sys.path.insert(0,str(P/'contour-occupancy'));import data
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 root=P/'public-lean-index-v19';path=root/(split+'-index.pt')
 audit=json.loads((root/(split+'.json')).read_text())
 assert hashlib.sha256(path.read_bytes()).hexdigest()==audit['index_sha256']
 base=LeanPublicIndex.load(path)
 ec=json.loads((P/'sketchy/classes.json').read_text())[split]
 data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 _,ql,q=data.load('sketch',ec);_,gl,g=data.load('photo',ec);del ec
 q=q[:,0].cuda();g=g.cuda();reports={};saved={}
 original=(base.state['hypotheses'],base.state['query_prior'])
 variants=[('baseline',*original)]+[(f'k{k}_p{p}',k,p) for k in [4,8,16,32] for p in [.5,.75,1.,1.25,1.5,2.,3.] if (k,p)!=original]
 for key,k,p in variants:
  state=dict(base.state);state.update(hypotheses=k,query_prior=p);method=LeanPublicIndex(state)
  sample=q[torch.linspace(0,len(q)-1,32).long().cuda()];batch=method.score(sample)
  assert torch.equal(batch,torch.cat([method.score(sample[i:i+1]) for i in range(len(sample))]))
  assert torch.equal(batch,method.score(sample.flip(0)).flip(0))
  ap,pr,check=evaluate(q,g,ql,gl,split,lambda a,b:method.score(a),data._retrieval_metrics)
  if key=='baseline':assert torch.equal(ap,torch.load(root/(split+'.pt'),weights_only=True)['ap'])
  saved[key+'_ap']=ap;saved[key+'_precision']=pr
  reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'hypotheses':k,'query_prior':p,'singleton_error':0.,'query_order_error':0.,**check}
  (O/(split+'-progress.json')).write_text(json.dumps(reports));print(split,key,reports[key],flush=True)
 torch.save(saved,O/(split+'.pt'))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'target_labels_in_inference':False,'unseen_tuning':True,'index_sha256':audit['index_sha256']},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
