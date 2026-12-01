from pathlib import Path
import sys,json,torch,hashlib
from frozen_index import FrozenPublicTextRetrieval
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-frozen-replay';O.mkdir(exist_ok=True)
sys.path.insert(0,str(P/'contour-occupancy'));import data
SETTINGS={'sketchy_1':(32,.5,4,1.),'sketchy_2':(32,0.,2,.5),'tuberlin':(64,.5,4,2.)}
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 ec=json.loads((P/'sketchy/classes.json').read_text())[split];data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 paths,ql,q=data.load('sketch',ec);gpaths,gl,g=data.load('photo',ec);del ec
 q=q[:,0].cuda();g=g.cuda();db=torch.load(P/'public-text-query/drawing-bank.pt',weights_only=True);pb=torch.load(P/'public-text-query/photo-bank.pt',weights_only=True);qb=torch.load(P/'public-coverage-prompts/line-bank.pt',weights_only=True)
 assert db['words']==pb['words']==qb['words']
 m,strength,k,prior=SETTINGS[split]
 index=FrozenPublicTextRetrieval(g,db['words'],db['bank'].cuda(),pb['bank'].cuda(),qb['bank'].cuda(),size=m,bias_strength=strength,hypotheses=k,query_prior=prior)
 rows=torch.linspace(0,len(q)-1,64).long().cuda();many=index.score(q[rows]);single=torch.cat([index.score(q[i:i+1]) for i in rows.tolist()]);error=float((many-single).abs().max());assert error==0.
 shuffled=torch.arange(len(rows)-1,-1,-1,device='cuda');sh=index.score(q[rows][shuffled]);order_error=float((sh-many[shuffled]).abs().max());assert order_error==0.
 ap,pr,check=evaluate(q,g,ql,gl,split,lambda a,b:index.score(a),data._retrieval_metrics)
 ref=torch.load(P/'public-text-hypotheses'/(split+'.pt'),weights_only=True);key='line_m'+str(m)+'_bias'+str(strength)+'_k'+str(k)+'_prior'+str(prior)
 replay=float((ap-ref[key+'_ap']).abs().max())
 from hypotheses import maximum_text_evidence
 projected=index.project(q)
 reference_ap,_,_=evaluate(projected,index.photo_evidence,ql,gl,split,lambda a,b:maximum_text_evidence(a,b,k,prior),data._retrieval_metrics)
 stable_replay=float((ap-reference_ap).abs().max());assert stable_replay==0.
 delta=float((ap-ref[key+'_ap']).mean()*100);assert abs(delta)<.005
 torch.save({'ap':ap,'precision':pr,'query_labels':ql,'gallery_labels':gl},O/(split+'.pt'))
 report={'split':split,'queries':len(q),'gallery':len(g),'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'legacy_float32_ap_max_error':replay,'legacy_float32_mAP_delta':delta,'stable_full_ap_replay_error':stable_replay,'singleton_score_max_error':error,'query_order_score_max_error':order_error,'query_check_count':len(rows),'selected_public_words':index.words,'configuration':index.metadata,'source_hashes':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in O.glob('*.py')},**check}
 (O/(split+'.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
