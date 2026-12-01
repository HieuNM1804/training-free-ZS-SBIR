import sys,json,hashlib,torch
from common import P,HASH,data,dataset,load_model,digest,TextCache,canon
from concept_evaluation import evaluate_concept_table
from transport_core import transport_bias,contrastive_table
O=P/'inductive-gallery-calibration';O.mkdir(exist_ok=True)
SOURCE=['a drawing of a {}.','a line drawing of a {}.','a black and white drawing of a {}.']
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 classes,paths,ql,q,gpaths,gl,g=dataset(split);model,tok=load_model();cache=TextCache(model,tok);names=[canon(c) for c in classes]
 target=cache.encode(['a photograph of a '+c+'.' for c in names]).cuda();gs=g@target.T
 biases={t:transport_bias(gs,t) for t in [.01,.02,.05]}
 table=contrastive_table(gs,'soft');reports={};saved={'query_labels':ql,'gallery_labels':gl};checks={}
 for si,template in enumerate(SOURCE):
  source=cache.encode([template.format(c) for c in names]).cuda();scores=q@source.T
  selected=torch.linspace(0,len(q)-1,64).long().cuda();individual=torch.cat([q[i:i+1]@source.T for i in selected.tolist()]);err=float((individual-scores[selected]).abs().max());assert err<2e-6
  for temp,(bias,diagnostic) in biases.items():
   for scale in [0.,.25,.5,1.,2.]:
    pred=(scores+scale*bias).argmax(1);solo=(individual+scale*bias).argmax(1);assert torch.equal(solo,pred[selected])
    ap,pr,check=evaluate_concept_table(table,pred,ql,gl,split,data._retrieval_metrics)
    key='s'+str(si)+'_t'+str(temp)+'_scale'+str(scale)
    reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),**check};saved[key+'_ap']=ap;saved[key+'_precision']=pr
    checks[key]={'query_singleton_max_error':err,'singleton_prediction_disagreements':0,'gallery_solver':diagnostic,'class_bias':bias.cpu().tolist()}
   (O/(split+'-progress.json')).write_text(json.dumps(reports,indent=2));print(split,si,temp,'best',max((v['mAP'],k) for k,v in reports.items()),flush=True)
 assert digest(model)==HASH
 torch.save(saved,O/(split+'.pt'));(O/(split+'-checks.json')).write_text(json.dumps(checks))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'source_templates':SOURCE,'query_independent':True,'calibration_data':'fixed gallery only; no query statistics','known_target_names':True,'instance_labels_in_scoring':False,'parameter_hash':HASH,'source_sha256':hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),'training':False,'gradients':False},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
