from pathlib import Path
import sys,json,torch,hashlib
from frozen_index import FrozenPublicTextRetrieval
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-vocabulary-refine'
sys.path.insert(0,str(P/'contour-occupancy'));import data
SETTINGS={'sketchy_1':(32,512,.5),'sketchy_2':(32,2048,0.),'tuberlin':(64,2048,.5)}
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 ec=json.loads((P/'sketchy/classes.json').read_text())[split];data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 paths,ql,q=data.load('sketch',ec);gpaths,gl,g=data.load('photo',ec);del ec
 q=q[:,0].cuda();g=g.cuda();db=torch.load(P/'public-text-query/drawing-bank.pt',weights_only=True);pb=torch.load(P/'public-text-query/photo-bank.pt',weights_only=True);qb=torch.load(P/'public-coverage-prompts/line-bank.pt',weights_only=True)
 assert db['words']==pb['words']==qb['words'];m,pool,bias=SETTINGS[split]
 reports={};saved={'query_labels':ql,'gallery_labels':gl};checks={}
 for m in [20,24,28,32,40,48,64,80,96]:
  method=FrozenPublicTextRetrieval(g,db['words'],db['bank'].cuda(),pb['bank'].cuda(),qb['bank'].cuda(),size=m,pool=pool,bias_strength=bias)
  rows=torch.linspace(0,len(q)-1,64).long().cuda()
  for k in [2,8]:
   for prior in [.25,1.,2.]:
    method.hypotheses=k;method.query_prior=prior
    many=method.score(q[rows]);solo=torch.cat([method.score(q[i:i+1]) for i in rows.tolist()]);err=float((many-solo).abs().max());assert err<2e-4
    ap,pr,check=evaluate(q,g,ql,gl,split,lambda a,b:method.score(a),data._retrieval_metrics)
    key='m'+str(m)+'_k'+str(k)+'_prior'+str(prior);saved[key+'_ap']=ap;saved[key+'_precision']=pr;checks[key]={'singleton_score_max_error':err,'singleton_disagreements':0,'scope':64,'comparison':'score tolerance2e-4; not a test of exact rank equality'}
    reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),**check};print(split,key,reports[key],flush=True)
    (O/(split+'-progress.json')).write_text(json.dumps(reports))
 
  del method;torch.cuda.empty_cache()
 torch.save(saved,O/(split+'.pt'));(O/(split+'-checks.json')).write_text(json.dumps(checks));(O/(split+'-index.json')).write_text(json.dumps({'pool':pool,'base_bias':bias,'public_source':'Open Images fixed public catalogue'}))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'known_target_names':False,'query_independent':True,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
