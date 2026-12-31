from common import *
import torch.nn.functional as F
unit=lambda x:F.normalize(x,dim=-1)
def readbase(split):
    b=Path('/kaggle/working/fp_text_b32')/split
    read=lambda s:t.from_numpy(np.load(b/(s+'.npy'))).cuda()
    return b,read
class Eval:
    def __init__(self,split,tag):
        t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=t.backends.cudnn.allow_tf32=False
        b,_=readbase(split);a=np.load(b/'eval.npz');self.tag=tag;self.x=t.from_numpy(a['ql']).cuda();self.y=t.from_numpy(a['pl']).cuda();self.k=0 if split.endswith('1') else 200
        self.g=t.arange(1,len(self.y)+1,device='cuda');self.best=-1;self.rows={};self.ref=np.load(b/'metrics.npz')['fp'][:,0 if not self.k else 1];self.err={};self.targets=a['classes']
    def score(self,key,q,p):
        assert key not in self.rows and (len(q),len(p))==(len(self.x),len(self.y))
        va=[];e=0.;check=np.linspace(0,len(q)-1,48,dtype=int)
        for i in range(0,len(q),384):
            batch=q[i:i+384];y=self.x[i:i+384];s=batch@p.T;assert t.isfinite(s).all()
            ix=t.argsort(s,dim=1,descending=True,stable=True)[:,:self.k or len(p)];rel=(self.y[ix]==y[:,None]).float();cnt=rel.cumsum(1)
            a=t.stack([100*(rel*cnt/self.g[:ix.shape[1]]).sum(1)/cnt[:,-1].clamp_min(1),cnt[:,99] if not self.k else cnt[:,199]/2],1);va.append(a)
            ids=check[(check>=i)&(check<i+len(y))]-i
            if len(ids):
                ref=t.cat(list(metrics.metric_batches(zip(ranked(s[ids]).cpu(),y[ids].cpu()),self.y.cpu(),self.k,200 if self.k else 100,1)))*100
                e=max(e,(ref-a[ids].cpu()).abs().max().item())
        assert e<.001;e=float(e);self.err[key]=e
        mat=t.cat(va).cpu().numpy();self.rows[key]=mat;ap,pr=mat.mean(0,dtype=float)
        if key=='FP':assert np.abs(self.ref-mat[:,0]).mean()<.0005
        log(key,round(ap,5),round(pr,5));self.best=max(self.best,ap)
    def save(self):
        a=np.stack(list(self.rows.values()),1)
        np.savez_compressed(self.tag+'.npz',score=a,y=self.x.cpu().numpy(),names=list(self.rows),classes=self.targets,err=list(self.err.values()))
        log('DONE',self.tag,len(self.rows),self.best,t.cuda.max_memory_allocated())
