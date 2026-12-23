"""Full cross-benchmark configuration transfer; profiles are frozen before evaluation."""
from pathlib import Path
import sys,json,torch
from build_public_method import build_public_method
from text_encoder import FrozenTextEncoder,digest
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-profile-transfer-v23'
sys.path.insert(0,str(P/'contour-occupancy'));import data
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 ec=json.loads((P/'sketchy/classes.json').read_text())[split]
 data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 _,ql,q=data.load('sketch',ec);_,gl,g=data.load('photo',ec);del ec
 q=q[:,0].cuda();g=g.cuda();enc=FrozenTextEncoder()
 db=torch.load(P/'public-text-query/drawing-bank.pt',weights_only=True)
 pb=torch.load(P/'public-text-query/photo-bank.pt',weights_only=True)
 settings=json.loads((O/'best_settings.json').read_text());reports={};saved={};assets={}
 for profile,setting in settings.items():
  method=build_public_method(g,db['words'],db['bank'].cuda(),pb['bank'].cuda(),enc,
   setting['method'],setting['vocabulary']['mode'],setting['vocabulary']['partition_mode'])
  sample=q[torch.linspace(0,len(q)-1,64).long().cuda()];scores=method.score(sample)
  assert torch.equal(scores,torch.cat([method.score(sample[i:i+1]) for i in range(len(sample))]))
  assert torch.equal(scores,method.score(sample.flip(0)).flip(0))
  ap,pr,check=evaluate(q,g,ql,gl,split,lambda a,b:method.score(a),data._retrieval_metrics)
  if profile==split:assert torch.equal(ap,torch.load(P/'public-release-replay-v23'/(split+'.pt'),weights_only=True)['ap'])
  reports[profile]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'singleton_error':0.,'query_order_error':0.,**check}
  saved[profile+'_ap']=ap;saved[profile+'_precision']=pr;assets[profile]=method.metadata
  print(split,profile,reports[profile],flush=True)
  (O/(split+'-progress.json')).write_text(json.dumps(reports));del method;torch.cuda.empty_cache()
 enc.verify();torch.save(saved,O/(split+'.pt'))
 (O/(split+'-assets.json')).write_text(json.dumps(assets))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'parameter_hash':digest(enc.model),'target_labels_in_inference':False,'transfer_diagnostic':True},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
