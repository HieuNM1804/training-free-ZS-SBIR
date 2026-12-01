import sys,json,hashlib,torch
from common import P,HASH,data,dataset,canon
from evaluation import evaluate
O=P/'photo-text-query';O.mkdir(exist_ok=True)
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 classes,paths,ql,q,gpaths,gl,g=dataset(split)
 src=torch.load(P/'sketch-caption-query/drawing.pt',weights_only=True);dst=torch.load(P/'sketch-caption-query/photo.pt',weights_only=True)
 words=src['words'];A=len(src['attributes']);reports={};saved={'query_labels':ql,'gallery_labels':gl};chosen={}
 def record(name,features):
  ap,pr,check=evaluate(q,features,ql,gl,split,lambda x,y:x@y.T,data._retrieval_metrics)
  saved[name+'_ap']=ap;saved[name+'_precision']=pr;reports[name]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),**check}
  print(split,name,reports[name],flush=True);(O/(split+'-progress.json')).write_text(json.dumps(reports,indent=2))
 for label,idx in [('public601',list(range(601))),('closed',[words.index(canon(c)) for c in classes])]:
  photo=dst['bank'][idx].cuda();drawing=src['bank'][idx].cuda();nominal=(g@photo[:,0].T).topk(4,dim=-1).indices
  record(label+'_noun',drawing[nominal[:,0],0])
  for k in [1,4]:
   picks=[]
   for lo in range(0,len(g),128):
    ids=nominal[lo:lo+128,:k];candidates=photo[ids].flatten(1,2);best=torch.einsum('bd,bcd->bc',g[lo:lo+128],candidates).argmax(1)
    noun=ids.gather(1,(best//A)[:,None]).squeeze(1);picks.append(noun*A+best%A)
   picks=torch.cat(picks);name=label+'_caption'+str(k)
   record(name,drawing.flatten(0,1)[picks]);record(name+'_noun_control',drawing[picks//A,0]);chosen[name]=picks.cpu()
 torch.save({**saved,'selected':chosen},O/(split+'.pt'));(O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'parameter_hash':HASH,'source_sha256':hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),'training':False,'gradients':False},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
