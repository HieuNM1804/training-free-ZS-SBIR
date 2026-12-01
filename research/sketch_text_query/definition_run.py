import sys,json,hashlib,torch
from common import P,HASH,data,dataset,load_model,digest,TextCache,canon
from definitions import DESCRIPTIONS,ALIASES
from concept_evaluation import evaluate_concept_table
from transport_core import contrastive_table
O=P/'inductive-definition-query';O.mkdir(exist_ok=True)
SOURCE=['a drawing of a {}.','a line drawing of a {}.','a black and white drawing of a {}.']
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 classes,paths,ql,q,gpaths,gl,g=dataset(split);model,tok=load_model();cache=TextCache(model,tok);names=[canon(c) for c in classes]
 assert all(c in DESCRIPTIONS for c in names)
 variants={'name':names,'alias':[ALIASES.get(c,c) for c in names],'definition':[c+', '+DESCRIPTIONS[c] for c in names],'description':[DESCRIPTIONS[c] for c in names]}
 predictions={};checks={};prompts={}
 for si,template in enumerate(SOURCE):
  for vn,values in variants.items():
   ss=[template.format(v) for v in values];bank=cache.encode(ss).cuda();score=q@bank.T;pred=score.argmax(1);key='s'+str(si)+'_'+vn
   rows=torch.linspace(0,len(q)-1,64).long().cuda();solo=torch.cat([q[i:i+1]@bank.T for i in rows.tolist()]);error=float((solo-score[rows]).abs().max());assert error<2e-6 and torch.equal(solo.argmax(1),pred[rows])
   predictions[key]=pred;prompts[key]=ss;checks[key]={'singleton_logit_max_error':error,'prediction_disagreements':0}
 reports={};saved={'query_labels':ql,'gallery_labels':gl}
 for target_name in ['name','alias','definition']:
  sentences=['a photograph of a '+v+'.' for v in variants[target_name]];bank=cache.encode(sentences).cuda();scores=g@bank.T;prompts['target_'+target_name]=sentences
  for mode in ['margin','soft']:
   table=contrastive_table(scores,mode)
   for source_key,pred in predictions.items():
    ap,pr,check=evaluate_concept_table(table,pred,ql,gl,split,data._retrieval_metrics);key=source_key+'_target'+target_name+'_'+mode
    saved[key+'_ap']=ap;saved[key+'_precision']=pr;reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),**check}
  (O/(split+'-progress.json')).write_text(json.dumps(reports));print(split,target_name,'best',max((r['mAP'],k) for k,r in reports.items()),flush=True)
 assert digest(model)==HASH
 torch.save(saved,O/(split+'.pt'));(O/(split+'-checks.json')).write_text(json.dumps(checks));(O/(split+'-prompts.json')).write_text(json.dumps(prompts))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'query_independent':True,'known_target_names':True,'instance_labels_in_scoring':False,'parameter_hash':HASH,'source_sha256':hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),'training':False,'gradients':False},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
