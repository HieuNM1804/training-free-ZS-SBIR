import sys,json,time,hashlib,torch
import torch.nn.functional as F
from common import P,HASH,data,dataset,canon
from evaluation import evaluate
O=P/'sketch-text-dominant';O.mkdir(exist_ok=True)
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 classes,paths,ql,q,gpaths,gl,g=dataset(split)
 src=torch.load(P/'sketch-caption-query/drawing.pt',weights_only=True);dst=torch.load(P/'sketch-caption-query/photo.pt',weights_only=True)
 words=src['words'];reports={};saved={'query_labels':ql,'gallery_labels':gl}
 def record(name,features):
  start=time.time();ap,pr,check=evaluate(F.normalize(features,dim=-1),g,ql,gl,split,lambda x,y:x@y.T,data._retrieval_metrics)
  saved[name+'_ap']=ap;saved[name+'_precision']=pr;reports[name]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'seconds':time.time()-start,**check}
  print(split,name,reports[name],flush=True);(O/(split+'-progress.json')).write_text(json.dumps(reports,indent=2))
 record('visual_only',q)
 for label,indices in [('public601',list(range(601))),('closed',[words.index(canon(c)) for c in classes])]:
  sb=src['bank'][indices,0].cuda();tb=dst['bank'][indices,0].cuda();ids=(q@sb.T).argmax(-1);s=sb[ids];t=tb[ids]
  record(label+'_text_only',t)
  for strength in [4.,8.,16.,32.]:
   record(label+'_add_'+str(strength),q+strength*t)
   record(label+'_edit_'+str(strength),q+strength*(t-s))
  cosine=(s*t).sum(-1,keepdim=True).clamp(-1,1);sine=(1-cosine.square()).clamp_min(1e-12).sqrt();u=(t-cosine*s)/sine
  qs=(q*s).sum(-1,keepdim=True);qu=(q*u).sum(-1,keepdim=True)
  rotated=q+((cosine-1)*qs-sine*qu)*s+(sine*qs+(cosine-1)*qu)*u
  record(label+'_rotation',rotated)
 torch.save(saved,O/(split+'.pt'))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'parameter_hash':HASH,'source_sha256':hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),'training':False,'gradients':False,'instance_labels_in_scoring':False},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
