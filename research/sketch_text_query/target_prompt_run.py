import sys,json,hashlib,torch
from common import P,HASH,data,dataset,load_model,digest,TextCache,canon
from concept_evaluation import evaluate_concept_table
from evaluation import evaluate
O=P/'single-target-prompt';O.mkdir(exist_ok=True)
SOURCE=['a drawing of a {}.','a line drawing of a {}.','a black and white drawing of a {}.']
TARGET=['a photo of the {}.','a photo of a {}.','a photograph of a {}.','a close-up photo of a {}.','a photo of a single {}.','an image of a {}.','a photo of the object {}.','a photo of a {}, without background.']
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 classes,paths,ql,q,gpaths,gl,g=dataset(split);model,tok=load_model();cache=TextCache(model,tok);names=[canon(c) for c in classes]
 preds=[(q@cache.encode([s.format(c) for c in names]).cuda().T).argmax(1) for s in SOURCE]
 reports={};saved={'query_labels':ql,'gallery_labels':gl}
 for ti,template in enumerate(TARGET):
  bank=cache.encode([template.format(c) for c in names]).cuda();gs=g@bank.T;tops=gs.topk(2,dim=1);rival=tops.values[:,:1].expand_as(gs).clone();rival.scatter_(1,tops.indices[:,:1],tops.values[:,1:2])
  for mode,table in [('raw',gs),('margin',gs-rival),('soft',100*gs-torch.logsumexp(100*gs,dim=1,keepdim=True))]:
   for si,pred in enumerate(preds):
    ap,pr,check=evaluate_concept_table(table.T,pred,ql,gl,split,data._retrieval_metrics)
    name='s'+str(si)+'_t'+str(ti)+'_'+mode
    if ti==0:
     aa,pp,_=evaluate(pred,table,ql,gl,split,lambda ids,values:values[:,ids].T,data._retrieval_metrics)
     error=float((ap-aa).abs().max());assert error<2e-6;check['full_expansion_error']=error
    reports[name]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),**check};saved[name+'_ap']=ap;saved[name+'_precision']=pr
   print(split,ti,mode,{k:round(v['mAP'],5) for k,v in reports.items() if '_t'+str(ti)+'_' in k},flush=True)
  (O/(split+'-progress.json')).write_text(json.dumps(reports,indent=2))
 assert digest(model)==HASH
 torch.save(saved,O/(split+'.pt'));(O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'source_templates':SOURCE,'target_templates':TARGET,'known_target_names':True,'instance_labels_in_scoring':False,'parameter_hash':HASH,'source_sha256':hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),'training':False,'gradients':False},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
