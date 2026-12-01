import sys,json,hashlib,torch
from common import P,HASH,data,dataset,canon
from evaluation import evaluate
O=P/'text-hypothesis-retrieval';O.mkdir(exist_ok=True)
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 classes,paths,ql,q,gpaths,gl,g=dataset(split)
 src=torch.load(P/'sketch-caption-query/drawing.pt',weights_only=True);dst=torch.load(P/'sketch-caption-query/photo.pt',weights_only=True);words=src['words']
 reports={};saved={'query_labels':ql,'gallery_labels':gl}
 def record(name,query,photo,scorer):
  ap,pr,check=evaluate(query,photo,ql,gl,split,scorer,data._retrieval_metrics)
  saved[name+'_ap']=ap;saved[name+'_precision']=pr;reports[name]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),**check}
  print(split,name,reports[name],flush=True);(O/(split+'-progress.json')).write_text(json.dumps(reports,indent=2))
 for label,idx in [('public601',list(range(601))),('closed',[words.index(canon(c)) for c in classes])]:
  ds=src['bank'][idx,0].cuda();ps=dst['bank'][idx,0].cuda();qs=q@ds.T;gs=g@ps.T
  top=gs.topk(2,dim=1);rival=top.values[:,0,None].expand_as(gs).clone();rival.scatter_(1,top.indices[:,:1],top.values[:,1:2])
  evidence=gs-rival
  for k in [1,2,4]:
   candidates=qs.topk(k,dim=1)
   for beta in [0.,.5,1.,2.]:
    sparse=torch.full_like(qs,-torch.inf);sparse.scatter_(1,candidates.indices,100*beta*(candidates.values-candidates.values[:,:1]))
    def score(a,b):
     rows=[]
     for row in a:
      ix=row.isfinite().nonzero().flatten();rows.append((row[ix]+100*b[:,ix]).amax(1))
     return torch.stack(rows)
    record(label+'_k'+str(k)+'_prior'+str(beta),sparse,evidence,score)
 torch.save(saved,O/(split+'.pt'));(O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'parameter_hash':HASH,'source_sha256':hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),'training':False,'gradients':False},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
