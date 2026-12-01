import sys,json,hashlib,torch
from common import P,HASH,data,dataset,load_model,digest,TextCache,canon
from concept_evaluation import evaluate_concept_table
O=P/'text-grounded-hypothesis';O.mkdir(exist_ok=True)
SOURCE=['a drawing of a {}.','a line drawing of a {}.','a black and white drawing of a {}.']
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 classes,paths,ql,q,gpaths,gl,g=dataset(split);model,tok=load_model();cache=TextCache(model,tok);names=[canon(c) for c in classes];C=len(names)
 target=cache.encode(['a photo of the '+c+'.' for c in names]).cuda();logits=g@target.T
 top=logits.topk(2,dim=1);rival=top.values[:,:1].expand_as(logits).clone();rival.scatter_(1,top.indices[:,:1],top.values[:,1:2]);margin=logits-rival
 bank=margin.topk(64,dim=0).indices.T
 reports={};saved={'query_labels':ql,'gallery_labels':gl,'support_indices':bank.cpu()}
 support={}
 for k in [4,16,64]:
  photos=g[bank[:,:k]].reshape(C*k,-1)
  support[k]=torch.cat([torch.logsumexp((100*z@photos.T).reshape(len(z),C,k),dim=2)-__import__('math').log(k) for z in q.split(256)])
 for si,template in enumerate(SOURCE):
  src=cache.encode([template.format(c) for c in names]).cuda();text=100*q@src.T
  for k in [4,16,64]:
   for weight in [0.,.25,.5,1.]:
    for candidates in [2,4]:
     ids=text.topk(candidates,dim=1).indices;fused=text+weight*support[k]
     pred=ids.gather(1,fused.gather(1,ids).argmax(1,keepdim=True)).flatten()
     ap,pr,check=evaluate_concept_table(margin.T,pred,ql,gl,split,data._retrieval_metrics)
     key='s'+str(si)+'_n'+str(k)+'_w'+str(weight)+'_k'+str(candidates)
     saved[key+'_ap']=ap;saved[key+'_precision']=pr;reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'query_top1':float((pred.cpu()==ql).float().mean()*100),**check}
   print(split,si,k,'best',max((v['mAP'],key) for key,v in reports.items()),flush=True)
   (O/(split+'-progress.json')).write_text(json.dumps(reports,indent=2))
 assert digest(model)==HASH
 torch.save(saved,O/(split+'.pt'));(O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'source_templates':SOURCE,'known_target_names':True,'instance_labels_in_scoring':False,'parameter_hash':HASH,'source_sha256':hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),'training':False,'gradients':False},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
