from pathlib import Path
import sys,json,torch,hashlib
from frozen_index import FrozenPublicTextRetrieval
from text_encoder import FrozenTextEncoder
from lexical_filter import public_lexical_indices
from hypotheses import maximum_text_evidence
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-statistical-calibration'
sys.path.insert(0,str(P/'contour-occupancy'));import data
SETTINGS={'sketchy_1':(32,512,.5,16,1.,'physical',0,100.),'sketchy_2':(32,2048,0.,2,.25,'nouns',4,50.),'tuberlin':(64,2048,.5,16,2.,'all',1,50.)}
TEMPLATES=['a photo of the {}.','a photograph of a {}.','a photo of a single {}.','an image of a {}.','a close-up photo of a {}.']
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 ec=json.loads((P/'sketchy/classes.json').read_text())[split];data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 _,ql,q=data.load('sketch',ec);_,gl,g=data.load('photo',ec);del ec
 q=q[:,0].cuda();g=g.cuda();db=torch.load(P/'public-text-query/drawing-bank.pt',weights_only=True);pb=torch.load(P/'public-text-query/photo-bank.pt',weights_only=True);qb=torch.load(P/'public-coverage-prompts/line-bank.pt',weights_only=True)
 m,pool,bias,k,prior,filter_mode,ti,scale=SETTINGS[split];ids=public_lexical_indices(db['words'],filter_mode);words=[db['words'][i] for i in ids]
 method=FrozenPublicTextRetrieval(g,words,db['bank'][ids].cuda(),pb['bank'][ids].cuda(),qb['bank'][ids].cuda(),size=m,pool=pool,bias_strength=bias,hypotheses=k,query_prior=prior)
 enc=FrozenTextEncoder();bank=enc.encode([TEMPLATES[ti].format(w) for w in method.words]);scores=scale*(g@bank.T);normalizer=torch.logsumexp(scores,1,keepdim=True)
 reports={};saved={'query_labels':ql,'gallery_labels':gl};checks={}
 method.photo_evidence=scores-normalizer
 method.query_prior=2. if split=='sketchy_1' else prior
 gallery_source=g@method.source.T;gallery_target=g@pb['bank'][ids].cuda()[method.indices].T
 for domain,values in [('source',gallery_source),('target',gallery_target)]:
  stats={'mean':values.mean(0),'median':values.median(0).values,'logmean':.1*(torch.logsumexp(values/.1,0)-__import__('math').log(len(g)))}
  for stat,center in stats.items():
   for strength in [.25,.5,.75,1.]:
    method.query_bias=-strength*(center-center.mean())
    rows=torch.linspace(0,len(q)-1,32).long().cuda();many=method.score(q[rows]);solo=torch.cat([method.score(q[i:i+1]) for i in rows.tolist()]);assert torch.equal(many,solo)
    ap,pr,check=evaluate(q,g,ql,gl,split,lambda a,b:method.score(a),data._retrieval_metrics);key=domain+'_'+stat+'_b'+str(strength)
    saved[key+'_ap']=ap;saved[key+'_precision']=pr;checks[key]={'singleton_score_error':0.,'singleton_disagreements':0}
    reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),**check};print(split,key,reports[key],flush=True);(O/(split+'-progress.json')).write_text(json.dumps(reports))
 enc.verify();torch.save(saved,O/(split+'.pt'));(O/(split+'-checks.json')).write_text(json.dumps(checks));(O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'public_words':method.words,'settings':SETTINGS[split],'known_target_names':False,'query_independent':True,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':
 for s in sys.argv[1:]:run(s)
