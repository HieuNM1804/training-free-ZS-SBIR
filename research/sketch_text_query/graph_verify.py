from pathlib import Path
import sys,json,torch,numpy as np
P=Path('/kaggle/working/clip-rank');O=P/'graph-text-decoding'
sys.path.insert(0,str(O))
from common import dataset,load_model,TextCache,canon,data,digest,HASH
from evaluation import evaluate
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 classes,paths,ql,q,gpaths,gl,g=dataset(split);model,tok=load_model();cache=TextCache(model,tok);names=[canon(c) for c in classes]
 src=cache.encode(['a black and white drawing of a '+c+'.' for c in names]).cuda();dst=cache.encode(['a photograph of a '+c+'.' for c in names]).cuda()
 logits=((q@src.T)/.02).cpu().numpy();old=torch.load(O/(split+'.pt'),weights_only=True);nn=old['neighbors'][:,:8].numpy()
 assert np.all(nn!=np.arange(len(q))[:,None]);assert all(len(set(row))==8 for row in nn)
 fq=q.cpu().numpy();rows=np.linspace(0,len(q)-1,128).astype(int);sim=fq[rows]@fq.T;sim[np.arange(len(rows)),rows]=-np.inf
 cutoff=np.partition(sim,-8,axis=1)[:,-8];deficit=float(np.maximum(0,cutoff-sim[np.arange(len(rows))[:,None],nn[rows]].min(1)).max());assert deficit<2e-6
 def balance(z):
  K=np.exp(z.astype(np.float64)-z.max(1,keepdims=True));v=np.ones(K.shape[1])
  for i in range(100):
   u=1/(K@v);nv=(len(K)/K.shape[1])/(K.T@u);delta=np.max(np.abs(np.log(nv)-np.log(v)));v=nv
   if delta<1e-8:break
  p=K*v;p/=p.sum(1,keepdims=True);return p.astype(np.float32)
 prob=balance(logits)
 for _ in range(10):prob=balance(logits+4*prob[nn].mean(1))
 pred=prob.argmax(1);key='k8_strength4.0_balancedTrue';disagree=int(np.sum(pred!=old[key+'_prediction'].numpy()));assert disagree==0
 gs=g@dst.T;top=gs.topk(2,dim=1);rival=top.values[:,:1].expand_as(gs).clone();rival.scatter_(1,top.indices[:,:1],top.values[:,1:2]);margin=gs-rival
 ap,pr,check=evaluate(torch.tensor(pred,device='cuda'),margin,ql,gl,split,lambda ids,values:values[:,ids].T,data._retrieval_metrics)
 error=float((ap-old[key+'_ap']).abs().max());assert error<2e-6;assert digest(model)==HASH
 report={'split':split,'queries':len(q),'gallery':len(g),'mAP':float(ap.mean()*100),'ap_max_error':error,'independent_assignment_disagreements':disagree,'neighbor_score_deficit':deficit,'soft_class_mass_error':float(np.max(np.abs(prob.mean(0)-1/len(names)))),'parameter_hash':HASH,**check}
 (O/(split+'-independent-verify.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
