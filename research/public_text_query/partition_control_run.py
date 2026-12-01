"""Gallery slice ordering control, with no true labels in partition selection."""
from pathlib import Path
import sys,json,copy,torch
from build_public_method import build_public_method,parse_configuration
from stable_coarsening import StableCoarseningStudy,gallery_partition
from coarsening_index import CoarseningStudy
from text_encoder import FrozenTextEncoder,digest
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-partition-control-v21'
sys.path.insert(0,str(P/'contour-occupancy'));import data
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 ec=json.loads((P/'sketchy/classes.json').read_text())[split]
 data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 _,ql,q=data.load('sketch',ec);_,gl,g=data.load('photo',ec);del ec
 q=q[:,0].cuda();g=g.cuda();enc=FrozenTextEncoder()
 db=torch.load(P/'public-text-query/drawing-bank.pt',weights_only=True)
 pb=torch.load(P/'public-text-query/photo-bank.pt',weights_only=True)
 settings=json.loads((O/'best_settings.json').read_text())[split]
 cfg=copy.deepcopy(settings['method']);tol=cfg['coarsening_tolerance'];cfg['coarsening_tolerance']=None
 config=parse_configuration(cfg);reports={};saved={};assets={}
 modes=['identity','frequency2000'] if split=='sketchy_2' else [settings['vocabulary']['mode']]
 for vocab in modes:
  base=build_public_method(g,db['words'],db['bank'].cuda(),pb['bank'].cuda(),enc,cfg,vocab,settings['vocabulary']['partition_mode'])
  for mode in (['global'] if split=='tuberlin' else ['legacy','public_word']):
   if mode=='global':study=CoarseningStudy(base,g,enc,config,'average_precision')
   else:study=StableCoarseningStudy(base,g,enc,config,5,mode)
   if mode=='public_word':
    core=base.retrieval
    while not hasattr(core,'index'):core=core.retrieval if hasattr(core,'retrieval') else core.core
    assignment=core.index.photo_evidence.argmax(1);names=core.index.words;n=len(names)
    assert torch.equal(gallery_partition(assignment,names,5),gallery_partition(n-1-assignment,list(reversed(names)),5))
   method,meta=study.build(tol);key=vocab+'_'+mode
   sample=q[:64];score=method.score(sample)
   assert torch.equal(score,torch.cat([method.score(sample[i:i+1]) for i in range(len(sample))]))
   ap,pr,check=evaluate(q,g,ql,gl,split,lambda a,b:method.score(a),data._retrieval_metrics)
   reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'singleton_error':0.,**check}
   saved[key+'_ap']=ap;saved[key+'_precision']=pr;assets[key]=meta
   print(split,key,reports[key],flush=True);(O/(split+'-progress.json')).write_text(json.dumps(reports))
 enc.verify();torch.save(saved,O/(split+'.pt'))
 (O/(split+'-assets.json')).write_text(json.dumps(assets))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'parameter_hash':digest(enc.model),'target_labels_in_inference':False},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
