from .role_ztrace import io,t,nt,normalize,metric,np,charges
import os
@t.inference_mode()
def run():
    io.setup();t.set_num_threads(3);r,c=nt.cached();T=c['N'].cuda()
    q,p=[(100*(c[k].cuda()@v.T)).softmax(1) for k,v in zip(('q','g'),T)]
    U=normalize(T[1]-T[1].mean(0),dim=1)
    def rival(u):return p*((p@u)@u.T-p)
    rows=[rival(U),rival(U[np.random.default_rng(42).permutation(len(U))]),p.square()]
    g=t.from_numpy(r['g']).cuda();s=t.from_numpy(r['s']).cuda();y=g[s]
    sums=t.zeros(25,2,4,device='cuda',dtype=t.double);err=[];num=0
    for i in range(0,len(q),64):
        h=slice(i,i+64);v=q[h]@p.T;w,n=charges(v,y[h],s[h],g);num+=int(n)
        w=w[:2];a=metric.evaluate.batched_metrics(v.cpu(),y[h].cpu(),g.cpu(),0,100)[:,0]
        err.append([np.abs(a.numpy()-r['N'][h,0]).max(),(w.sum(-1)+a.cuda()-1).abs().max().item()]);assert v.min()>0
        x=t.stack([w.sum(-1)]+[(w*((q[h]@u.T)/v)).sum(-1) for u in rows],2)
        sums.index_add_(0,y[h].long(),x.transpose(0,1))
        if i%4096==0:print(i,flush=True)
    print(sums.sum(0),np.max(err,0))
    np.savez_compressed(io.OUT/'role_nrival.npz',sums=sums.cpu().numpy(),err=np.max(err,0),pairs=num,code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),ev=io.sha(metric.evaluate.__file__),dev=os.environ['CUDA_VISIBLE_DEVICES'])
if __name__=='__main__':run()
