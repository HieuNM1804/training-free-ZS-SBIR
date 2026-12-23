"""Measure dependence of source assignment on original local edge angles across redraws."""
from pathlib import Path
from .radial import io,torch,np,normalize
from . import native_ties as nt,refine_measure as rm,code_dominance as cp

def geometry(a):
    u=torch.as_tensor(a,dtype=torch.double,device='cuda')
    z=u/u[:,0].sum(1)[:,None,None].clamp_min(1.e-14)
    m=z[:,0];o=z[:,1:].sum(2);j=z[:,1:]-o[:,:,None]*m[:,None,:]
    assert j.sum(2).abs().max()<1.e-11
    return [normalize(v,dim=1) for v in (m-m.mean(1,keepdim=True),o,j.flatten(1))]

def stages(c):
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    reader=io.visual.VisualReadouts(ck);v=reader.visual
    mu,sd=[torch.tensor(x,device='cuda')[:,None,None] for x in (io.CLIP_MEAN,io.CLIP_STD)]
    tables=[];err=0.
    for key,paths in zip(('q','g'),io.paths()):
        U=torch.empty((len(paths),13,768),device='cuda')
        for i,b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True)):
            sl=slice(64*i,64*(i+1))
            x=b.cuda().permute(0,3,1,2).contiguous().float()/255
            z=v.conv1((x-mu)/sd).flatten(2).transpose(1,2)
            z=v.ln_pre(torch.cat((v.class_embedding.expand(len(z),1,-1),z),1)+v.positional_embedding).transpose(0,1)
            for l,layer in enumerate(reader.blocks):
                z=layer(z);U[sl,l]=normalize(z[0],dim=1)
            t=v.ln_post(z[0])
            U[sl,12]=normalize(t,dim=1)
            err=max(err,float((normalize(t@v.proj,dim=1)-c[key][sl].cuda()).abs().max()))
            if i%96==0:print(key,i,err,flush=True)
        tables.append(U)
    assert err<1.e-5
    return tables,err

def assignment(A,loc):
    gap=cp.pair_matrix(A,loc)
    return .5+.5*gap.sign()

def sample(V,U,loc):
    n=loc.bincount();n2=n[:,None]*n[None,:]
    assert n.min()>0 and len(n)==100
    ij=(loc[:,None]*100+loc[None,:]).flatten()
    def av(t):
        s=torch.bincount(ij,weights=t.flatten(),minlength=10000).view(100,100)/n2
        s.fill_diagonal_(0)
        return s
    v=av(V)
    res=[]
    for u in U:
        p=av(u);den=p*(1-p)
        cov=av(u*V)-p*v
        res.extend([p.sum(),den.sum(),cov.sum(),(den>0).double().sum()])
    return torch.stack([v.sum(),*res])/9900

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3)
    shp=io.OUT/'shape_trace.npz'
    assert io.sha(shp)=='c914a5d8dba987f941789e67fddd0dfb6c51287cd7e9c9546166da9144170f59'
    shape=np.load(shp);r,c=nt.cached();T,m=rm.bank(c)
    for k in ('s','g'):np.testing.assert_array_equal(r[k],shape[k])
    (E,F),err=stages(c)
    X=c['q'].cuda();Y=c['g'].cuda()
    Q=rm.embed(X,T[0],m,False);G=rm.embed(Y,T[1],m,False)
    s=torch.from_numpy(r['s']).long().cuda();g=torch.from_numpy(r['g']).long().cuda()
    y=g[s];idx=s.unique();mu=m.double()/m.double().sum()
    geo=list(zip(geometry(shape['sketch']),geometry(shape['photo'])))
    records=[]
    for j in range(25):
        ii=(y==j).nonzero().flatten();jj=idx[g[idx]==j]
        loc=torch.searchsorted(jj,s[ii])
        U=[assignment(a[ii]@b[jj].T,loc) for a,b in geo]
        matrices=[E[ii,l].double()@F[jj,l].double().T for l in range(13)]
        A=Q[ii].double();B=G[jj].double()
        z=(A@B.T).log()
        a=A.log()-.5*mu.log();b=B.log()-.5*mu.log()
        cov=((a-(a@mu)[:,None])*mu)@(b-(b@mu)[:,None]).T
        matrices.extend([X[ii].double()@Y[jj].double().T,z,cov])
        records.append(torch.stack([sample(assignment(v,loc),U,loc) for v in matrices]).cpu())
        if j%5==0:print('analysis',j,flush=True)
    out=torch.stack(records).numpy()
    print(out.mean(0)[:,[0,10,11]]*100,flush=True)
    np.savez_compressed(io.OUT/'direction_layers.npz',x=out,err=err,shape=io.sha(shp),
        ref=io.sha(io.OUT/'native_support.npz'),nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),
        cp=io.sha(cp.__file__),code=io.sha(__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
