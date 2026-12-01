import sys,json,hashlib,torch
from common import P,HASH,data,dataset,load_model,digest,TextCache,canon
from concept_evaluation import evaluate_concept_table
from graph_prior_core import balanced_posterior,neighbors,graph_decode
from transport_core import contrastive_table
O=P/'graph-prior-audit';O.mkdir(exist_ok=True)
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 classes,paths,ql,q,gpaths,gl,g=dataset(split);model,tok=load_model();cache=TextCache(model,tok);names=[canon(c) for c in classes]
 source=cache.encode(['a black and white drawing of a '+c+'.' for c in names]).cuda();target=cache.encode(['a photograph of a '+c+'.' for c in names]).cuda()
 logits=(q@source.T)/.02;table=contrastive_table(g@target.T);nn=neighbors(q)
 reports={};saved={'query_labels':ql,'gallery_labels':gl,'neighbors':nn.cpu()};diagnostics={}
 def record(key,prob,errors):
  pred=prob.argmax(1);ap,pr,check=evaluate_concept_table(table,pred,ql,gl,split,data._retrieval_metrics)
  reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'query_top1':float((pred.cpu()==ql).float().mean()*100),**check}
  saved[key+'_ap']=ap;saved[key+'_precision']=pr;saved[key+'_prediction']=pred.cpu();diagnostics[key]=errors
  print(split,key,reports[key],flush=True);(O/(split+'-progress.json')).write_text(json.dumps(reports,indent=2))
 p,error=balanced_posterior(logits);record('transport_control',p,[error]);record('independent_text',logits.softmax(1),[])
 ref=torch.load(P/'transport-text-decoding'/(split+'.pt'),weights_only=True);assert float((saved['transport_control_ap']-ref['s2_uniform_t0.02_f1.0_ap']).abs().max())<2e-6
 uniform=torch.full((len(names),),1/len(names),device=q.device)
 priors={'query':logits.softmax(1).mean(0),'gallery':(100*g@target.T).softmax(1).mean(0)}
 for source,estimated in priors.items():
  for fraction in [0.,.25,.5,.75,1.]:
   prior=(1-fraction)*uniform+fraction*estimated
   p,errors=graph_decode(logits,nn[:,:8],4.,True,prior=prior)
   key=source+'_fraction'+str(fraction);record(key,p,{'errors':errors,'prior':prior.cpu().tolist()})
 assert digest(model)==HASH
 torch.save(saved,O/(split+'.pt'));(O/(split+'-diagnostics.json')).write_text(json.dumps(diagnostics))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'known_target_names':True,'transductive_query_batch':True,'instance_labels_in_scoring':False,'parameter_hash':HASH,'source_sha256':hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),'training':False,'gradients':False},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
