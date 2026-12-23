from pathlib import Path
import sys,json,torch
from lean_index import LeanPublicIndex
from pair_decision import PairDecision
from text_encoder import FrozenTextEncoder,digest
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-pair-decision-v23'
sys.path.insert(0,str(P/'contour-occupancy'));import data
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 ec=json.loads((P/'sketchy/classes.json').read_text())[split]
 data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 _,ql,q=data.load('sketch',ec);_,gl,g=data.load('photo',ec);del ec
 q=q[:,0].cuda();g=g.cuda();enc=FrozenTextEncoder()
 base=LeanPublicIndex.load(P/'public-lean-index-v23'/(split+'-index.pt'))
 meta=json.loads((P/'public-release-replay-v23'/(split+'.json')).read_text())['metadata']
 names=[r['selected']['text'].split(' also known as ')[0] for r in meta['coarsening']['decisions']]
 reports={};saved={};assets={}
 for key,connector in [('baseline',None),('native_top1',', not '),('not',', not '),('rather',' rather than '),('and',' and ')]:
  if key=='baseline':method=base
  else:
   method=PairDecision(base,names,enc,connector);assets[key]=method.metadata
   if key=='native_top1':method.mode='native_top1'
  sample=q[torch.linspace(0,len(q)-1,64).long().cuda()];scores=method.score(sample)
  assert torch.equal(scores,torch.cat([method.score(sample[i:i+1]) for i in range(len(sample))]))
  assert torch.equal(scores,method.score(sample.flip(0)).flip(0))
  ap,pr,check=evaluate(q,g,ql,gl,split,lambda a,b:method.score(a),data._retrieval_metrics)
  if key=='baseline':assert torch.equal(ap,torch.load(P/'public-release-replay-v23'/(split+'.pt'),weights_only=True)['ap'])
  saved[key+'_ap']=ap;saved[key+'_precision']=pr
  reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'singleton_error':0.,'query_order_error':0.,**check}
  print(split,key,reports[key],flush=True);(O/(split+'-progress.json')).write_text(json.dumps(reports))
 enc.verify();torch.save(saved,O/(split+'.pt'))
 (O/(split+'-assets.json')).write_text(json.dumps(assets))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'parameter_hash':digest(enc.model),'target_labels_in_inference':False},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
