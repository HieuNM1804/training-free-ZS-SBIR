from pathlib import Path
import sys,json,torch,hashlib
from frozen_index import FrozenPublicTextRetrieval
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-replay-audit';O.mkdir(exist_ok=True)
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
 rows=torch.linspace(0,len(q)-1,64).long().cuda();many=index.score(q[rows]);single=torch.cat([index.score(q[i:i+1]) for i in rows.tolist()]);error=float((many-single).abs().max());assert error<2e-4
 shuffled=torch.arange(len(rows)-1,-1,-1,device='cuda');sh=index.score(q[rows][shuffled]);order_error=float((sh-many[shuffled]).abs().max());assert order_error<2e-4
 ap,pr,check=evaluate(q,g,ql,gl,split,lambda a,b:index.score(a),data._retrieval_metrics)
 ref=torch.load(P/'public-text-hypotheses'/(split+'.pt'),weights_only=True);key='line_m'+str(m)+'_bias'+str(strength)+'_k'+str(k)+'_prior'+str(prior)
 replay=float((ap-ref[key+'_ap']).abs().max())
 from hypotheses import maximum_text_evidence
 from inference import PublicTextIndex
 from coverage_scale import coverage_order
 from calibration import transport_bias
 legacy=PublicTextIndex(g,db['bank'].cuda(),pb['bank'].cuda());order,_=coverage_order(legacy,temperature_scale=70.)
 legacy_method=legacy.configure(indices=order[:m]);legacy_method.source=qb['bank'].cuda()[order[:m]]
 legacy_bias,_=transport_bias(legacy_method.scores,.05)
 legacy_scores=q@legacy_method.source.T+strength*legacy_bias
 legacy_table=legacy_method.table('soft')
 fullap,fullpr,fullcheck=evaluate(legacy_scores,legacy_table,ql,gl,split,lambda a,b:maximum_text_evidence(a,b,k,prior),data._retrieval_metrics)
 fullerr=float((fullap-ref[key+'_ap']).abs().max());assert fullerr<2e-6
 package_scores=q@index.source.T+index.query_bias
 pc_ap,_,_=evaluate(package_scores,index.photo_evidence,ql,gl,split,lambda a,b:maximum_text_evidence(a,b,k,prior),data._retrieval_metrics)
 audit={'old_formula_replay_error':fullerr,'package_full_matrix_replay_error':float((pc_ap-ref[key+'_ap']).abs().max()),'indices_equal':torch.equal(index.indices,order[:m]),'query_matrix_error':float((package_scores-legacy_scores).abs().max()),'gallery_table_error':float((index.photo_evidence-legacy_table).abs().max()),'batched_vs_reference_mAP_delta':float((ap-ref[key+'_ap']).mean()*100),'changed_query_aps':int(((ap-ref[key+'_ap']).abs()>2e-6).sum())}
 (O/(split+'-audit.json')).write_text(json.dumps(audit,indent=2));print('AUDIT',split,json.dumps(audit),flush=True)
 torch.save({'ap':ap,'precision':pr,'query_labels':ql,'gallery_labels':gl},O/(split+'.pt'))
 report={'split':split,'queries':len(q),'gallery':len(g),'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'full_ap_replay_error':replay,'singleton_score_max_error':error,'query_order_score_max_error':order_error,'query_check_count':len(rows),'selected_public_words':index.words,'configuration':index.metadata,'source_hashes':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in O.glob('*.py')},**check}
 (O/(split+'.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
