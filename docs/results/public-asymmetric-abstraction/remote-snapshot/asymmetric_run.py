from pathlib import Path
import sys,json,torch,hashlib
from best_index import PublicRetrieval
from best_audit_run import CONFIGS
from asymmetric_index import AsymmetricPublicRetrieval
from text_encoder import FrozenTextEncoder,digest
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-asymmetric-abstraction'
sys.path.insert(0,str(P/'contour-occupancy'));import data
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 ec=json.loads((P/'sketchy/classes.json').read_text())[split];data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 _,ql,q=data.load('sketch',ec);_,gl,g=data.load('photo',ec);del ec
 q=q[:,0].cuda();g=g.cuda();db=torch.load(P/'public-text-query/drawing-bank.pt',weights_only=True);pb=torch.load(P/'public-text-query/photo-bank.pt',weights_only=True)
 assert db['words']==pb['words'];enc=FrozenTextEncoder();reports={};saved={'query_labels':ql,'gallery_labels':gl};assets={}
 base=PublicRetrieval(g,db['words'],db['bank'].cuda(),pb['bank'].cuda(),enc,CONFIGS[split])
 for mode in ['identity','head','parent1','parent2','latent1','latent2']:
  index=AsymmetricPublicRetrieval(base,g,enc,mode)
  rows=torch.linspace(0,len(q)-1,32).long().cuda();a=index.score(q[rows]);b=torch.cat([index.score(q[i:i+1]) for i in rows.tolist()]);assert torch.equal(a,b)
  assert torch.equal(index.score(q[rows.flip(0)]),a.flip(0))
  ap,pr,check=evaluate(q,g,ql,gl,split,lambda a,b:index.score(a),data._retrieval_metrics)
  saved[mode+'_ap']=ap;saved[mode+'_precision']=pr;assets[mode]=index.metadata
  reports[mode]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'singleton_score_error':0.,'query_order_score_error':0.,'independence_check_queries':32,**check}
  if mode=='identity':
   ref=torch.load(P/'public-best-audit'/(split+'.pt'),weights_only=True)['ap'];delta=float((ap-ref).mean()*100);assert abs(delta)<.001
   reports[mode].update(reference_mAP_delta=delta,reference_ap_max_error=float((ap-ref).abs().max()))
  print(split,mode,reports[mode],flush=True);(O/(split+'-progress.json')).write_text(json.dumps(reports))
  torch.save(saved,O/(split+'.pt'));del index;torch.cuda.empty_cache()
 enc.verify();(O/(split+'-assets.json')).write_text(json.dumps(assets))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'known_target_names':False,'query_independent':True,'parameter_hash':digest(enc.model),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':
 for s in sys.argv[1:]:run(s)