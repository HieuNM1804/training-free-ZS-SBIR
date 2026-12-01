import sys,json,time,hashlib,torch
import torch.nn.functional as F
from common import P,HASH,data,dataset,load_model,digest,TextCache,canon
from evaluation import evaluate
O=P/'sketch-contrast-query';O.mkdir(exist_ok=True)
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 classes,paths,ql,q,gpaths,gl,g=dataset(split);model,tok=load_model();cache=TextCache(model,tok)
 words=json.loads((P/'words.json').read_text());reports={};saved={'query_labels':ql,'gallery_labels':gl};texts={}
 def record(name,features):
  ap,pr,check=evaluate(F.normalize(features,dim=-1),g,ql,gl,split,lambda x,y:x@y.T,data._retrieval_metrics)
  saved[name+'_ap']=ap;saved[name+'_precision']=pr;reports[name]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),**check}
  print(split,name,reports[name],flush=True);(O/(split+'-progress.json')).write_text(json.dumps(reports,indent=2))
 for label,vocab in [('public601',words),('closed',[canon(c) for c in classes])]:
  src=cache.encode(['a drawing of a '+w+'.' for w in vocab]).cuda();dst=cache.encode(['a photo of the '+w+'.' for w in vocab]).cuda()
  ids=(q@src.T).topk(2,dim=-1).indices.cpu().tolist();a=[vocab[x[0]] for x in ids];b=[vocab[x[1]] for x in ids]
  ds1=['a drawing of a '+x+', not a '+y+'.' for x,y in zip(a,b)];ds2=['a drawing of a '+y+', not a '+x+'.' for x,y in zip(a,b)]
  winner=((q*(cache.encode(ds1).cuda()-cache.encode(ds2).cuda())).sum(-1)<0).cpu().tolist()
  chosen=[y if w else x for x,y,w in zip(a,b,winner)];rival=[x if w else y for x,y,w in zip(a,b,winner)]
  for mode,cs,rs in [('native',a,b),('contrast_choice',chosen,rival)]:
   base=cache.encode(['a photo of the '+c+'.' for c in cs]).cuda();record(label+'_'+mode+'_bare',base)
   sentences=['a photo of a '+c+', not a '+r+'.' for c,r in zip(cs,rs)];positive=cache.encode(sentences).cuda()
   negative=cache.encode(['a photo of a '+r+', not a '+c+'.' for c,r in zip(cs,rs)]).cuda()
   record(label+'_'+mode+'_sentence',positive);record(label+'_'+mode+'_margin',positive-negative);texts[label+'_'+mode]=sentences
 assert digest(model)==HASH
 torch.save(saved,O/(split+'.pt'));(O/(split+'-queries.json')).write_text(json.dumps(texts));(O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'parameter_hash':HASH,'source_sha256':hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),'training':False,'gradients':False},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
