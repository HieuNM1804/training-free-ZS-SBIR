from pathlib import Path
import sys,json,torch,hashlib
from cumulative_index import CumulativeTextRetrieval
from text_encoder import FrozenTextEncoder
from lexical_filter import public_lexical_indices
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-cumulative-selection'
sys.path.insert(0,str(P/'contour-occupancy'));import data
SETTINGS={'sketchy_1':(32,512,.5,16,1.),'sketchy_2':(32,2048,0.,2,.25),'tuberlin':(64,2048,.5,16,2.)}
TEMPLATES=['a photo of the {}.','a photograph of a {}.','a photo of a single {}.','an image of a {}.','a close-up photo of a {}.']
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 ec=json.loads((P/'sketchy/classes.json').read_text())[split];data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 paths,ql,q=data.load('sketch',ec);gpaths,gl,g=data.load('photo',ec);del ec
 q=q[:,0].cuda();g=g.cuda();db=torch.load(P/'public-text-query/drawing-bank.pt',weights_only=True);pb=torch.load(P/'public-text-query/photo-bank.pt',weights_only=True);qb=torch.load(P/'public-coverage-prompts/line-bank.pt',weights_only=True)
 assert db['words']==pb['words']==qb['words'];m,pool,bias,k,prior=SETTINGS[split]
 enc=FrozenTextEncoder();reports={};saved={'query_labels':ql,'gallery_labels':gl};checks={};assets={}
 for objective in ['probabilistic','log','capped']:
  mode={'sketchy_1':'physical','sketchy_2':'nouns','tuberlin':'all'}[split]
  ids=public_lexical_indices(db['words'],mode);words=[db['words'][i] for i in ids]
  for candidate_pool in [512,2048]:
   method=CumulativeTextRetrieval(g,words,db['bank'][ids].cuda(),pb['bank'][ids].cuda(),qb['bank'][ids].cuda(),size=m,pool=candidate_pool,objective=objective,bias_strength=bias,hypotheses=k,query_prior=prior)
   template,scale=TEMPLATES[{'sketchy_1':0,'sketchy_2':4,'tuberlin':1}[split]],(100. if split=='sketchy_1' else 50.)
   bank=enc.encode([template.format(w) for w in method.words]);method.photo_evidence=(scale*(g@bank.T)).log_softmax(1)
   rows=torch.linspace(0,len(q)-1,32).long().cuda();many=method.score(q[rows]);solo=torch.cat([method.score(q[j:j+1]) for j in rows.tolist()]);assert torch.equal(many,solo)
   ap,pr,check=evaluate(q,g,ql,gl,split,lambda a,b:method.score(a),data._retrieval_metrics)
   key=objective+'_pool'+str(candidate_pool);saved[key+'_ap']=ap;saved[key+'_precision']=pr;checks[key]={'singleton_score_error':0.,'singleton_disagreements':0}
   assets[key]={'selected_words':method.words,'eligible_words':len(words),'template':template,'scale':scale}
   reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),**check};print(split,key,reports[key],flush=True);(O/(split+'-progress.json')).write_text(json.dumps(reports))
   del method;torch.cuda.empty_cache()
 enc.verify();torch.save(saved,O/(split+'.pt'));(O/(split+'-checks.json')).write_text(json.dumps(checks));(O/(split+'-prompts.json')).write_text(json.dumps(assets))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'known_target_names':False,'query_independent':True,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
