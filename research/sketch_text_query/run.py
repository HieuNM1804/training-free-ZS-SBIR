import json,time,sys,hashlib
import torch
from common import P,O,HASH,data,dataset,load_model,digest,TextCache,canon
from evaluation import evaluate
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 classes,paths,ql,q,gpaths,gl,g=dataset(split)
 model,tok=load_model();cache=TextCache(model,tok)
 words=json.loads((P/'words.json').read_text());names=[canon(c) for c in classes]
 vocabs={'public601':words,'augmented':list(dict.fromkeys(words+names)),'closed':names}
 native_d=torch.load(P/'drawing.pt',weights_only=True).cuda();native_p=torch.load(P/'photo.pt',weights_only=True).cuda()
 a=(100*q@native_d.T).softmax(-1);b=(100*g@native_p.T).softmax(-1)
 reports={};saved={'query_labels':ql,'gallery_labels':gl};queries={}
 def record(name,x,y):
  start=time.time();ap,pr,check=evaluate(x,y,ql,gl,split,lambda aa,bb:aa@bb.T,data._retrieval_metrics)
  saved[name+'_ap']=ap;saved[name+'_precision']=pr
  reports[name]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'seconds':time.time()-start,**check}
  if name=='baseline':
   ref=torch.load(P/'original-only-baseline'/(split+'.pt'),weights_only=True);err=float((ap-ref['ap']).abs().max());assert err<2e-6;reports[name]['baseline_replay_error']=err
  print(split,name,reports[name],flush=True);(O/(split+'-progress.json')).write_text(json.dumps(reports,indent=2))
 record('baseline',a,b);record('visual_only',q,g)
 for label,vocab in vocabs.items():
  source=cache.encode(['a drawing of a '+w+'.' for w in vocab]).cuda()
  target=cache.encode(['a photo of the '+w+'.' for w in vocab]).cuda()
  scores=q@source.T;ids=scores.topk(4,dim=-1).indices.cpu().tolist()
  record(label+'_semantic_control',(100*scores).softmax(-1),(100*g@target.T).softmax(-1))
  for n in [1,2,4]:
   sentences=['a photo of the '+', '.join(vocab[j] for j in row[:n])+'.' for row in ids]
   features=cache.encode(sentences).cuda();key=label+'_sentence'+str(n)
   queries[key]=sentences;record(key,features,g)
 assert digest(model)==HASH
 torch.save(saved,O/(split+'.pt'));(O/(split+'-queries.json')).write_text(json.dumps(queries))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'text_cache_entries':cache.count,'parameter_hash':HASH,'source_sha256':hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),'image_views':'original','gradients':False,'training':False,'target_class_names_used':['augmented','closed'],'instance_labels_in_scoring':False},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
