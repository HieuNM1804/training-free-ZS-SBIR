from pathlib import Path
import sys,json,torch,hashlib,time
from wide_index import WidePublicRetrieval
from hypotheses import maximum_text_evidence
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-wide-hypotheses'
sys.path.insert(0,str(P/'contour-occupancy'));import data
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 ec=json.loads((P/'sketchy/classes.json').read_text())[split];data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 _,ql,q=data.load('sketch',ec);_,gl,g=data.load('photo',ec);del ec
 q=q[:,0].cuda();g=g.cuda();sb=torch.load(P/'public-coverage-prompts/line-bank.pt',weights_only=True);pb=torch.load(P/'public-text-query/photo-bank.pt',weights_only=True)
 assert sb['words']==pb['words'];reports={};saved={'query_labels':ql,'gallery_labels':gl};assets={};start=time.time()
 for lexical in ['all','physical']:
  index=WidePublicRetrieval(g,pb['words'],sb['bank'].cuda(),pb['bank'].cuda(),lexical);index.prior=.5 if split=='sketchy_2' else 2.
  projected=index.project(q);assets[lexical]=index.metadata
  for strength in [0.,.5]:
   index.bias_strength=strength;cached=projected-strength*index.median
   for k in [1,4,16,64,256]:
    index.hypotheses=k;mode=lexical+'_bias'+str(strength)+'_k'+str(k)
    rows=torch.linspace(0,len(q)-1,8).long().cuda();a=index.score(q[rows]);b=torch.cat([index.score(q[i:i+1]) for i in rows.tolist()]);assert torch.equal(a,b)
    assert torch.equal(a,maximum_text_evidence(cached[rows],index.table,k,index.prior))
    ap,pr,check=evaluate(torch.arange(len(q),device='cuda'),g,ql,gl,split,lambda rows,b:maximum_text_evidence(cached[rows],index.table,k,index.prior),data._retrieval_metrics)
    reports[mode]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'singleton_score_error':0.,'cached_score_error':0.,'independence_check_queries':8,**check}
    saved[mode+'_ap']=ap;saved[mode+'_precision']=pr
    print(split,mode,reports[mode],flush=True);(O/(split+'-progress.json')).write_text(json.dumps(reports));torch.save(saved,O/(split+'.pt'))
  del index,projected,cached;torch.cuda.empty_cache()
 (O/(split+'-assets.json')).write_text(json.dumps(assets))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'known_target_names':False,'query_independent':True,'seconds':time.time()-start,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':
 for s in sys.argv[1:]:run(s)