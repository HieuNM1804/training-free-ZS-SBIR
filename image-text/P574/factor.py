import numpy as np, torch as t, sys,json, time
from pathlib import Path

def possibility(x):
    v,i=x.sort(descending=True,dim=-1)
    v=v.double()
    z=v*t.arange(v.size(-1),device=v.device,dtype=t.float64)+v.flip(-1).cumsum(-1).flip(-1)
    out=t.empty_like(x);out.scatter_(-1,i,z.clamp(0,1).to(x.dtype));return out

def prepare(x):
    return x,t.cat([possibility(b)for b in x.split(192)])

def pair(q,bank):
    p,pi=bank
    root=t.sqrt(q);root=root/root.sum()
    return t.stack([q@p.T,possibility(q)@p.T,q@pi.T,root@p.T])

def evaluate(scores,labels,truth,cut):
    # Same column ordering and CPU topk as P554.
    assert t.isfinite(scores).all() and scores.min()>=0 and scores.max()<=1.00001
    kd=((scores+1.)*.5).clamp(t.finfo(t.float32).eps,1.)
    order=kd.topk(cut,sorted=True).indices
    rel=(labels[order]==truth).float()
    ap=(rel.cumsum(1)/t.arange(1,cut+1).float()*rel).sum(1)/rel.sum(1).clamp_min(1)
    return t.stack([ap,rel[:,:200].mean(1),rel[:,0]])

def main(k,m):
    sys.path.insert(0,str(Path.cwd().parent))
    from tf_sbir import metrics
    t.set_num_threads(1); t.set_grad_enabled(False); t.backends.cuda.matmul.allow_tf32=False
    idx=np.array(m.pop('idx'))
    ref=json.loads(Path('encoded.json').read_text());assert all(m[j]==ref[j] for j in m)
    N=m['n'];cut=200 if k else N
    g=np.load('eval.npz');labs=t.from_numpy(g['p']).long();y=g['q'][idx]
    pp=np.memmap('posterior_p.bin',dtype='<f4',mode='c',shape=(N,32875))
    qq=np.memmap('posterior_q.bin',dtype='<f4',mode='c',shape=(m['nq'],32875))
    p=t.from_numpy(pp).cuda();assert (p.sum(1)-1).abs().max()<2e-5
    bank=prepare(p);ap=[];t0=time.time();checks=[]
    for i,j in enumerate(idx):
        q=t.from_numpy(qq[j]).cuda()
        assert abs(q.sum().item()-1)<2e-5
        scores=pair(q,bank).cpu()
        rec=evaluate(scores,labs,int(y[i]),cut)
        if i in [0,len(idx)-1]:
            refscore=metrics.evaluate_batch([(row,int(y[i])) for row in scores],labs,200 if k else 0,200 if k else 100)
            err=abs(t.as_tensor(refscore)[:,0]-rec[0]).max().item();checks.append(err);assert err<2e-5,err
            sub=t.arange(0,N,119,device=p.device)
            alt=pair(q,prepare(p[sub])).cpu();drift=(scores[:,::119]-alt).abs().max().item();checks.append(drift);assert drift<2e-5,drift
        ap.append(rec.numpy())
        if i%200==0:print(i,time.time()-t0,flush=True)
    np.savez_compressed('p574.npz',scores=ap,y=y,idx=idx,checks=checks,psha=m['psha'],qsha=m['qsha'])
    print('done',flush=True)

if __name__=='__main__':
    k=int(sys.argv[1]);main(k,EXPECTED[k])
