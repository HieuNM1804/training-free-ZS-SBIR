from pathlib import Path
import sys,json,torch,hashlib
from frozen_index import FrozenPublicTextRetrieval
from text_encoder import FrozenTextEncoder
from sense_index import LexicalQueryIndex
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-word-senses'
sys.path.insert(0,str(P/'contour-occupancy'));import data
SETTINGS={'sketchy_1':(32,512,.5),'sketchy_2':(32,2048,0.),'tuberlin':(64,2048,.5)}
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 ec=json.loads((P/'sketchy/classes.json').read_text())[split];data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 paths,ql,q=data.load('sketch',ec);gpaths,gl,g=data.load('photo',ec);del ec
 q=q[:,0].cuda();g=g.cuda();db=torch.load(P/'public-text-query/drawing-bank.pt',weights_only=True);pb=torch.load(P/'public-text-query/photo-bank.pt',weights_only=True);qb=torch.load(P/'public-coverage-prompts/line-bank.pt',weights_only=True)
 assert db['words']==pb['words']==qb['words'];m,pool,bias=SETTINGS[split]
 base=FrozenPublicTextRetrieval(g,db['words'],db['bank'].cuda(),pb['bank'].cuda(),qb['bank'].cuda(),size=m,pool=pool,bias_strength=bias)
 encoder=FrozenTextEncoder();reports={};saved={'query_labels':ql,'gallery_labels':gl};checks={};prompts={}
 for mode in ['bare','first','multi']:
  method=LexicalQueryIndex(g,base.words,encoder,mode,base.query_bias)
  prompts[mode]={'source':method.source_text,'target':method.target_text}
  for k in [1,4,16]:
   for prior in ([1.] if k==1 else [.25,1.,2.]):
    rows=torch.linspace(0,len(q)-1,32).long().cuda();many=method.score(q[rows],k,prior);solo=torch.cat([method.score(q[i:i+1],k,prior) for i in rows.tolist()]);err=float((many-solo).abs().max());assert err==0.
    ap,pr,check=evaluate(q,g,ql,gl,split,lambda a,b:method.score(a,k,prior),data._retrieval_metrics)
    key=mode+'_k'+str(k)+'_prior'+str(prior);saved[key+'_ap']=ap;saved[key+'_precision']=pr;checks[key]={'singleton_score_error':err,'singleton_disagreements':0}
    reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),**check};print(split,key,reports[key],flush=True)
    (O/(split+'-progress.json')).write_text(json.dumps(reports))
 encoder.verify();torch.save(saved,O/(split+'.pt'));(O/(split+'-checks.json')).write_text(json.dumps(checks));(O/(split+'-prompts.json')).write_text(json.dumps(prompts))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'known_target_names':False,'query_independent':True,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
