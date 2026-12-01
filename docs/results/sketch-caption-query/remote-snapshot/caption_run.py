import sys,json,time,hashlib,torch
from common import P,HASH,data,dataset,canon
from evaluation import evaluate
O=P/'sketch-caption-query'
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 classes,paths,ql,q,gpaths,gl,g=dataset(split)
 src=torch.load(O/'drawing.pt',weights_only=True);dst=torch.load(O/'photo.pt',weights_only=True)
 assert src['words']==dst['words'] and src['attributes']==dst['attributes']
 words=src['words'];attrs=src['attributes'];A=len(attrs);reports={};saved={'query_labels':ql,'gallery_labels':gl};chosen={}
 def record(name,features):
  start=time.time();ap,pr,check=evaluate(features,g,ql,gl,split,lambda x,y:x@y.T,data._retrieval_metrics)
  saved[name+'_ap']=ap;saved[name+'_precision']=pr
  reports[name]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'seconds':time.time()-start,**check}
  print(split,name,reports[name],flush=True);(O/(split+'-progress.json')).write_text(json.dumps(reports,indent=2))
 for label,indices in [('public601',list(range(601))),('closed',[words.index(canon(c)) for c in classes])]:
  sb=src['bank'][indices].cuda();tb=dst['bank'][indices].cuda();flat=tb.flatten(0,1)
  nominal=(q@sb[:,0].T).topk(4,dim=-1).indices
  record(label+'_bare',tb[nominal[:,0],0])
  for k in [1,4]:
   picks=[]
   for lo in range(0,len(q),128):
    ids=nominal[lo:lo+128,:k];candidates=sb[ids].flatten(1,2)
    best=torch.einsum('bd,bcd->bc',q[lo:lo+128],candidates).argmax(1)
    noun=ids.gather(1,(best//A)[:,None]).squeeze(1);attribute=best%A
    picks.append(noun*A+attribute)
   picks=torch.cat(picks);key=label+'_caption_k'+str(k)
   chosen[key]={'noun_indices':[indices[int(i)] for i in (picks//A).cpu()],'attribute_indices':(picks%A).cpu().tolist()}
   record(key,flat[picks]);record(key+'_noun_control',tb[picks//A,0])
 torch.save(saved,O/(split+'.pt'));(O/(split+'-selected.json')).write_text(json.dumps(chosen))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'vocabulary_sizes':{'public601':601,'closed':len(classes)},'parameter_hash':HASH,'source_sha256':hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),'gradients':False,'training':False,'instance_labels_in_scoring':False},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
