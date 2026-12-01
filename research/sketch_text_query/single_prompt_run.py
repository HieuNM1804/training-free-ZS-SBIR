import sys,json,hashlib,torch
from common import P,HASH,data,dataset,load_model,digest,TextCache,canon
from evaluation import evaluate
O=P/'single-prompt-hypothesis';O.mkdir(exist_ok=True)
TEMPLATES=['a drawing of a {}.','a sketch of a {}.','a simple drawing of a {}.','a line drawing of a {}.','a black and white drawing of a {}.','a doodle of a {}.','a hand drawn sketch of a {}.','a {}.']
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 classes,paths,ql,q,gpaths,gl,g=dataset(split);model,tok=load_model();cache=TextCache(model,tok);names=[canon(c) for c in classes]
 target=cache.encode(['a photo of the '+c+'.' for c in names]).cuda();gs=g@target.T
 tops=gs.topk(2,dim=1);rival=tops.values[:,:1].expand_as(gs).clone();rival.scatter_(1,tops.indices[:,:1],tops.values[:,1:2]);margin=gs-rival
 reports={};saved={'query_labels':ql,'gallery_labels':gl}
 for i,template in enumerate(TEMPLATES):
  source=cache.encode([template.format(c) for c in names]).cuda();query=(q@source.T).argmax(1)
  for mode,table in [('raw',gs),('margin',margin),('soft_rival',100*gs-torch.logsumexp(100*gs,dim=1,keepdim=True))]:
   ap,pr,check=evaluate(query,table,ql,gl,split,lambda ids,values:values[:,ids].T,data._retrieval_metrics)
   name='prompt'+str(i)+'_'+mode;saved[name+'_ap']=ap;saved[name+'_precision']=pr
   reports[name]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'query_top1':float((query.cpu()==ql).float().mean()*100),**check}
   print(split,name,reports[name],flush=True);(O/(split+'-progress.json')).write_text(json.dumps(reports,indent=2))
 assert digest(model)==HASH
 torch.save(saved,O/(split+'.pt'));(O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'templates':TEMPLATES,'known_target_names':True,'instance_labels_in_scoring':False,'parameter_hash':HASH,'source_sha256':hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),'training':False,'gradients':False},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
