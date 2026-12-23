from pathlib import Path
import sys,json,torch,hashlib
from best_index import Configuration,PublicRetrieval
from text_encoder import FrozenTextEncoder,digest
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-best-audit'
sys.path.insert(0,str(P/'contour-occupancy'));import data
CONFIGS={'sketchy_1':Configuration(),'sketchy_2':Configuration(pool=2048,lexical_filter='nouns',source_prompt='a line drawing of a {}.',target_prompt='a close-up photo of a {}.',correction_domain='target',photo_scale=50.,hypotheses=2,query_prior=.25,target_alias_senses=3),'tuberlin':Configuration(size=64,pool=2048,lexical_filter='all',source_prompt='a line drawing of a {}.',target_prompt='a photograph of a {}.',correction_domain='target',correction_kind='transport',correction_temperature=.02,correction_strength=.75,photo_scale=50.)}
REF={'sketchy_1':('public-source-phrasing','prompt2'),'sketchy_2':('public-alias-queries','senses3_target'),'tuberlin':('public-calibration-refine','target_t0.02_b0.75')}
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 ec=json.loads((P/'sketchy/classes.json').read_text())[split];data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 paths,ql,q=data.load('sketch',ec);gpaths,gl,g=data.load('photo',ec);del ec
 q=q[:,0].cuda();g=g.cuda();db=torch.load(P/'public-text-query/drawing-bank.pt',weights_only=True);pb=torch.load(P/'public-text-query/photo-bank.pt',weights_only=True)
 assert db['words']==pb['words'];enc=FrozenTextEncoder();method=PublicRetrieval(g,db['words'],db['bank'].cuda(),pb['bank'].cuda(),enc,CONFIGS[split])
 rows=torch.linspace(0,len(q)-1,64).long().cuda();many=method.score(q[rows]);single=torch.cat([method.score(q[i:i+1]) for i in rows.tolist()]);assert torch.equal(single,many)
 permutation=torch.arange(63,-1,-1,device='cuda');assert torch.equal(method.score(q[rows][permutation]),many[permutation])
 ap,pr,check=evaluate(q,g,ql,gl,split,lambda a,b:method.score(a),data._retrieval_metrics)
 folder,key=REF[split];old=torch.load(P/folder/(split+'.pt'),weights_only=True)
 delta=float((ap-old[key+'_ap']).mean()*100);assert abs(delta)<.001
 enc.verify();torch.save({'ap':ap,'precision':pr,'query_labels':ql,'gallery_labels':gl},O/(split+'.pt'))
 report={'split':split,'queries':len(q),'gallery':len(g),'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'reference_mAP_delta':delta,'reference_ap_max_error':float((ap-old[key+'_ap']).abs().max()),'singleton_score_error':0.,'query_order_score_error':0.,'independence_check_queries':64,'method':method.metadata,'parameter_hash':digest(enc.model),'model_eval':not enc.model.training,**check}
 (O/(split+'.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':
 for s in sys.argv[1:]:run(s)
