import sys,json,hashlib,torch
from common import P,HASH,data,dataset,load_model,digest,TextCache,canon
from concept_evaluation import evaluate_concept_table
O=P/'transport-text-decoding';O.mkdir(exist_ok=True)
SOURCE=['a drawing of a {}.','a line drawing of a {}.','a black and white drawing of a {}.']
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 classes,paths,ql,q,gpaths,gl,g=dataset(split);model,tok=load_model();cache=TextCache(model,tok);names=[canon(c) for c in classes];C=len(names)
 target=cache.encode(['a photograph of a '+c+'.' for c in names]).cuda();gs=g@target.T
 top=gs.topk(2,dim=1);rival=top.values[:,:1].expand_as(gs).clone();rival.scatter_(1,top.indices[:,:1],top.values[:,1:2]);margin=gs-rival
 priors={'uniform':torch.full((C,),1/C,device='cuda'),'gallery':(100*gs).softmax(1).mean(0)}
 reports={};saved={'query_labels':ql,'gallery_labels':gl};diagnostics={}
 for si,template in enumerate(SOURCE):
  source=cache.encode([template.format(c) for c in names]).cuda();similarity=q@source.T
  for pn,prior in priors.items():
   for temperature in [.005,.01,.02,.05]:
    logK=(similarity.double()/temperature);v=torch.zeros(C,device='cuda',dtype=torch.float64)
    for iteration in range(300):
     u=-torch.logsumexp(logK+v,1);new=prior.double().log()+__import__('math').log(len(q))-torch.logsumexp(logK+u[:,None],0)
     difference=float((new-v).abs().max());v=new
     if difference<1e-8:break
    posterior=(logK+v).softmax(1);mass=posterior.mean(0);err=float((mass-prior).abs().max())
    for fraction in [.25,.5,1.]:
     pred=(logK+fraction*v).argmax(1);key='s'+str(si)+'_'+pn+'_t'+str(temperature)+'_f'+str(fraction)
     ap,pr,check=evaluate_concept_table(margin.T,pred,ql,gl,split,data._retrieval_metrics)
     saved[key+'_ap']=ap;saved[key+'_precision']=pr;reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'query_top1':float((pred.cpu()==ql).float().mean()*100),**check};diagnostics[key]={'iterations':iteration+1,'mass_max_error':err,'prior':prior.cpu().tolist(),'text_bias':(temperature*fraction*v).cpu().tolist()}
   (O/(split+'-progress.json')).write_text(json.dumps(reports,indent=2));print(split,si,pn,'best',max((v['mAP'],k) for k,v in reports.items()),flush=True)
 assert digest(model)==HASH
 torch.save(saved,O/(split+'.pt'));(O/(split+'-diagnostics.json')).write_text(json.dumps(diagnostics));(O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'source_templates':SOURCE,'known_target_names':True,'transductive_query_batch':True,'instance_labels_in_scoring':False,'parameter_hash':HASH,'source_sha256':hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),'training':False,'gradients':False},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
