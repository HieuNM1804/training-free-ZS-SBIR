import sys,json,hashlib,torch
from common import P,HASH,data,dataset,load_model,digest,TextCache,canon
from concept_evaluation import evaluate_concept_table
from transport_core import transport_bias,contrastive_table
O=P/'gallery-transport-text';O.mkdir(exist_ok=True)
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 classes,paths,ql,q,gpaths,gl,g=dataset(split);model,tok=load_model();cache=TextCache(model,tok);names=[canon(c) for c in classes]
 ds=cache.encode(['a black and white drawing of a '+c+'.' for c in names]).cuda();ps=cache.encode(['a photograph of a '+c+'.' for c in names]).cuda()
 qs=q@ds.T;gs=g@ps.T;qb,qd=transport_bias(qs,.02);pred=(qs+qb).argmax(1)
 reports={};saved={'query_labels':ql,'gallery_labels':gl,'query_prediction':pred.cpu()};diagnostics={'query':qd}
 def record(key,logits,mode):
  ap,pr,check=evaluate_concept_table(contrastive_table(logits,mode),pred,ql,gl,split,data._retrieval_metrics)
  reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),**check};saved[key+'_ap']=ap;saved[key+'_precision']=pr
  if key=='unmodified_margin':
   old=torch.load(P/'transport-text-decoding'/(split+'.pt'),weights_only=True);err=float((ap-old['s2_uniform_t0.02_f1.0_ap']).abs().max());assert err<2e-6;reports[key]['reference_error']=err
  print(split,key,reports[key],flush=True);(O/(split+'-progress.json')).write_text(json.dumps(reports,indent=2))
 for mode in ['margin','soft','raw']:record('unmodified_'+mode,gs,mode)
 for temp in [.005,.01,.02,.05]:
  bias,diag=transport_bias(gs,temp);diagnostics[str(temp)]=diag
  for fraction in [.25,.5,1.]:
   for mode in ['margin','soft']:
    key='t'+str(temp)+'_f'+str(fraction)+'_'+mode;record(key,gs+fraction*bias,mode)
 assert digest(model)==HASH
 torch.save(saved,O/(split+'.pt'));(O/(split+'-diagnostics.json')).write_text(json.dumps(diagnostics,indent=2))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'known_target_names':True,'instance_labels_in_scoring':False,'parameter_hash':HASH,'source_sha256':hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),'training':False,'gradients':False},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
