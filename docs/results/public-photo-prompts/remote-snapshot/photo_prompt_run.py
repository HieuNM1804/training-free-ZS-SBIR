from pathlib import Path
import sys,json,torch,hashlib
from frozen_index import FrozenPublicTextRetrieval
from text_encoder import FrozenTextEncoder
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-photo-prompts'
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
 method=FrozenPublicTextRetrieval(g,db['words'],db['bank'].cuda(),pb['bank'].cuda(),qb['bank'].cuda(),size=m,pool=pool,bias_strength=bias,hypotheses=k,query_prior=prior)
 enc=FrozenTextEncoder();reports={};saved={'query_labels':ql,'gallery_labels':gl};checks={}
 for i,template in enumerate(TEMPLATES):
  bank=enc.encode([template.format(w) for w in method.words]);scores=g@bank.T
  for scale in [50.,100.,200.]:
   method.photo_evidence=(scale*scores).log_softmax(1)
   rows=torch.linspace(0,len(q)-1,32).long().cuda();many=method.score(q[rows]);solo=torch.cat([method.score(q[j:j+1]) for j in rows.tolist()]);assert torch.equal(many,solo)
   ap,pr,check=evaluate(q,g,ql,gl,split,lambda a,b:method.score(a),data._retrieval_metrics)
   key='prompt'+str(i)+'_scale'+str(scale);saved[key+'_ap']=ap;saved[key+'_precision']=pr
   reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),**check};checks[key]={'singleton_score_error':0.,'singleton_disagreements':0};print(split,key,reports[key],flush=True);(O/(split+'-progress.json')).write_text(json.dumps(reports))
 enc.verify();torch.save(saved,O/(split+'.pt'));(O/(split+'-checks.json')).write_text(json.dumps(checks));(O/(split+'-prompts.json')).write_text(json.dumps({'words':method.words,'templates':TEMPLATES}))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'known_target_names':False,'query_independent':True,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
