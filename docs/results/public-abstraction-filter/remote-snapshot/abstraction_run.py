from pathlib import Path
import sys,json,torch,hashlib
from dataclasses import replace
from best_index import PublicRetrieval
from best_audit_run import CONFIGS
from abstraction_filter import abstraction_indices
from text_encoder import FrozenTextEncoder,digest
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-abstraction-filter'
sys.path.insert(0,str(P/'contour-occupancy'));import data
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 ec=json.loads((P/'sketchy/classes.json').read_text())[split];data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 _,ql,q=data.load('sketch',ec);_,gl,g=data.load('photo',ec);del ec
 q=q[:,0].cuda();g=g.cuda();db=torch.load(P/'public-text-query/drawing-bank.pt',weights_only=True);pb=torch.load(P/'public-text-query/photo-bank.pt',weights_only=True)
 assert db['words']==pb['words'];enc=FrozenTextEncoder();reports={};saved={'query_labels':ql,'gallery_labels':gl};checks={};assets={}
 for depth in [6,8,10,12]:
  ids=abstraction_indices(db['words'],depth);words=[db['words'][i] for i in ids]
  index=PublicRetrieval(g,words,db['bank'][ids].cuda(),pb['bank'][ids].cuda(),enc,CONFIGS[split])
  rows=torch.linspace(0,len(q)-1,32).long().cuda();a=index.score(q[rows]);b=torch.cat([index.score(q[i:i+1]) for i in rows.tolist()]);assert torch.equal(a,b)
  ap,pr,check=evaluate(q,g,ql,gl,split,lambda a,b:index.score(a),data._retrieval_metrics);key='depth'+str(depth)
  saved[key+'_ap']=ap;saved[key+'_precision']=pr;checks[key]={'singleton_disagreements':0,'singleton_score_error':0.};assets[key]=index.metadata
  reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'eligible_words':len(words),**check};print(split,key,reports[key],flush=True);(O/(split+'-progress.json')).write_text(json.dumps(reports))
  del index;torch.cuda.empty_cache()
 enc.verify();torch.save(saved,O/(split+'.pt'));(O/(split+'-checks.json')).write_text(json.dumps(checks));(O/(split+'-assets.json')).write_text(json.dumps(assets))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'known_target_names':False,'query_independent':True,'parameter_hash':digest(enc.model),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':
 for s in sys.argv[1:]:run(s)
