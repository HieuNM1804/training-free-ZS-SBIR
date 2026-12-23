"""Natural rival changes across domains. No new descriptors or transformed views."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm

def predict(v,t):
    x=(v@t.T).contiguous();z=x.topk(2,dim=1)
    a,b=z.indices.T
    parts=[]
    norm=t.square().sum(1)
    for l in range(0,len(x),256):
        sl=slice(l,l+256);i=a[sl]
        dist=(norm[i,None]+norm-2*(t[i]@t.T)).clamp_min(0.).sqrt()
        gap=z.values[sl,:1]-x[sl]
        dist.scatter_(1,i[:,None],1.)
        assert dist.min()>0
        m=(gap/dist).scatter_(1,i[:,None],torch.inf)
        k=m.argmin(1)
        if l==0:
            axis=t[i]-t[k]
            d=((v[sl]*axis).sum(1)/axis.norm(dim=1))
            torch.testing.assert_close(d,m.min(1).values,rtol=1.e-2,atol=3.e-6)
        parts.append(k)
    return x,torch.stack((a,b,torch.cat(parts)),1)

def measure(pick,tgt,topp,src,tgt_src,y,tgt_y):
    take=(pick[:,1]!=pick[:,2]).nonzero().flatten()
    out=[]
    for part in take.split(128):
        a,b,c=pick[part].T
        same_id=src[part,None]==tgt_src
        same=y[part,None]==tgt_y
        masks=(same_id,same&~same_id,~same)
        score=tgt[:,a].T
        def rates(mask,v):
            n=mask.sum(1)
            assert n.min()>0
            return (v*mask).sum(1)/n.double()
        rows=[]
        for rival in (b,c):
            w=tgt[:,rival].T
            rows.append(torch.stack([rates(m,v) for v in ((w>score).double()+.5*(w==score),rival[:,None]==topp) for m in masks],1))
        out.append(torch.stack(rows,1))
    return take.cpu().numpy(),torch.cat(out).cpu().numpy()

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached()
    T=rm.bank(c)[0]
    g=torch.from_numpy(r['g']).long().cuda();s=torch.from_numpy(r['s']).long().cuda()
    y=g[s];idx=torch.arange(len(g),device='cuda');base=s.unique()
    assert len(base)==2500
    fields={}
    for k,n in [('O',601),('U',33121)]:
        X,A=predict(c['q'].cuda(),T[0,:n])
        Y,B=predict(c['g'].cuda(),T[1,:n])
        if k=='O':
            np.testing.assert_array_equal(A[:,0].cpu().numpy(),r['Wqt'])
            np.testing.assert_array_equal(B[:,0].cpu().numpy(),r['Wgt'])
        for role,(ids,stats) in [('q',measure(A,Y,B[:,0],s,idx,y,g)),('g',measure(B[base],X,A[:,0],base,s,g[base],y))]:
            fields[k+role]=stats
            fields[k+role+'i']=ids if role=='q' else base.cpu().numpy()[ids]
            print(k,role,len(ids),stats.mean(0),flush=True)
        del X,Y
    np.savez_compressed(io.OUT/'decision_distance.npz',**fields,ref=io.sha(io.OUT/'native_support.npz'),
        nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),code=io.sha(__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
