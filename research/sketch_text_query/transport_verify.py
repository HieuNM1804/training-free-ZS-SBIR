from pathlib import Path
import sys,json,hashlib,numpy as np,torch
P=Path('/kaggle/working/clip-rank');O=P/'transport-text-decoding'
sys.path.insert(0,str(O));from common import dataset,load_model,TextCache,digest,HASH,canon,data
from concept_evaluation import evaluate_concept_table
from evaluation import evaluate
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 classes,paths,ql,q,gpaths,gl,g=dataset(split);model,tok=load_model();cache=TextCache(model,tok);names=[canon(c) for c in classes];C=len(names)
 target=cache.encode(['a photograph of a '+c+'.' for c in names]).cuda();source=cache.encode(['a black and white drawing of a '+c+'.' for c in names]).cuda()
 logits=(q@source.T).cpu().double().numpy();K=np.exp((logits-logits.max(1,keepdims=True))/.02);v=np.ones(C)
 for iteration in range(10000):
  u=1/(K@v);nv=(len(q)/C)/(K.T@u);nv/=np.exp(np.log(nv).mean());error=np.max(np.abs(np.log(nv)-np.log(v)));v=nv
  if error<1e-10:break
 post=K*v;post/=post.sum(1,keepdims=True);mass_error=float(np.max(np.abs(post.mean(0)-1/C)));assert mass_error<1e-8
 pred=torch.tensor(post.argmax(1),device='cuda');gs=g@target.T;top=gs.topk(2,dim=1);rival=top.values[:,:1].expand_as(gs).clone();rival.scatter_(1,top.indices[:,:1],top.values[:,1:2]);margin=gs-rival
 ap,pr,check=evaluate(pred,margin,ql,gl,split,lambda ids,values:values[:,ids].T,data._retrieval_metrics)
 reference=torch.load(O/(split+'.pt'),weights_only=True);key='s2_uniform_t0.02_f1.0';ae=float((ap-reference[key+'_ap']).abs().max());assert ae<2e-6
 native=(q@source.T).argmax(1);base,_,_=evaluate_concept_table(margin.T,native,ql,gl,split,data._retrieval_metrics)
 diag=json.loads((O/(split+'-diagnostics.json')).read_text())[key];bias=np.array(diag['text_bias']);original=(logits+bias).argmax(1);disagree=int(np.sum(original!=post.argmax(1)));assert disagree==0
 assert digest(model)==HASH
 report={'split':split,'queries':len(q),'gallery':len(g),'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'matched_independent_text_mAP':float(base.mean()*100),'ap_max_error':ae,'independent_solver_assignment_disagreements':disagree,'numpy_scaling_iterations':iteration+1,'mass_max_error':mass_error,'parameter_hash':HASH,**check}
 (O/(split+'-independent-verify.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
