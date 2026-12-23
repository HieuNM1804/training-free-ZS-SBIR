from .role_ztrace import io,t,np,metric,nt,wb,states
from .role_b1inverse import source,pv
import os
from pathlib import Path

def split(P):
    a,b,c=P;b=t.minimum(b,c);a=t.minimum(a,b)
    return t.stack((a,b-a,c-b),0).div(c.clamp_min(1e-35)).sqrt()

@t.inference_mode()
def run():
    reader=wb.setup();t.set_num_threads(2);r,c=nt.cached();tag=Path(__file__).stem
    B=tag=='role_bsign';k='B' if B else 'N';T=c['W' if B else 'N'].cuda()
    if B:m=pv.rebuild(*c['W'])
    stats=[]
    def lift(X,role):
        P=[(source(m,x) if B and not role else 100*(x@T[role].T)).softmax(1) for x in X[:,-3:].unbind(1)]
        w=P[-1];u=w
        if B:
            if role:u=X[:,-1].double()@m.output_atoms.T
            else:u=w/(w@m.output_atoms).norm(dim=1,keepdim=True)
        h=split(P);z=(u*h).float()
        t.testing.assert_close(z.square().sum(0),u.float().square(),rtol=2e-5,atol=1e-9)
        order=w.argsort(dim=1,descending=True,stable=True)
        pair=order.clone();pair[:,0:-1:2]=order[:,1::2];pair[:,1::2]=order[:,0:-1:2]
        perm=order.clone().scatter_(1,order,pair)
        assert t.equal(perm.gather(1,perm),t.arange(w.size(1),device=w.device)[None,:].expand_as(perm))
        if not role:return z,None
        opposite=(u.sign()!=u.gather(1,perm).sign())
        assert t.equal(opposite,opposite.gather(1,perm))
        stats.append(t.stack([opposite.sum(),(u*u*opposite).sum(),(u*u).sum()]))
        return z,(u*h.gather(2,perm[None].expand_as(h))).float(),opposite
    Y,sy=states(reader.visual,c,1);X,sx=states(reader.visual,c,0)
    G=t.empty(3,len(Y),T.size(1),device='cuda');V=t.empty_like(G)
    mask=t.empty(G.shape[1:],device=G.device,dtype=t.bool)
    for i in range(0,len(Y),128):
        h=slice(i,i+128);G[:,h],V[:,h],mask[h]=lift(Y[h],1)
    opposite=t.where(mask,V,G);same=t.where(mask,G,V)
    g=t.from_numpy(r['g']);y=g[r['s']];out=[]
    for i in range(0,len(X),64):
        h=slice(i,i+64);q,u=lift(X[h],0);row=[]
        for L,R in [(q,G),(q,opposite),(q,same),(q,V)]:
            v=sum(L[z]@R[z].T for z in range(3))
            row.append(t.cat([metric.evaluate.batched_metrics(v.cpu(),y[h],g,l,b) for l,b in [(0,100),(200,200)]],1))
        out.append(t.stack(row,1))
        if i%4096==0:print(k,i,flush=True)
    x=t.cat(out);print(x.double().mean(0))
    a=t.zeros(25,4,4,dtype=t.double).index_add_(0,y.long(),x.double())
    np.savez_compressed(io.OUT/(tag+'.npz'),sums=a.numpy(),stats=t.stack(stats).sum(0).cpu().numpy(),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),ev=io.sha(metric.evaluate.__file__),dev=os.environ['CUDA_VISIBLE_DEVICES'],sx=sx,sy=sy)
if __name__=='__main__':run()
