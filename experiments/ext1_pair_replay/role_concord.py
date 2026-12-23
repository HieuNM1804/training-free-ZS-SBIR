from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm

def counts(K,loc):
    D=K.gather(1,loc[:,None])-K
    a=.5+.5*D[:,loc].sign();b=a.T
    return torch.stack([a*b,a*(1-b),(1-a)*b,(1-a)*(1-b)])

def compare(v,origin,peak,loc,W,mask):
    z=counts(v,loc);c=counts(origin,loc);sub=counts(v-peak,loc)
    B=z[1]+z[2];agree=z[1]*c[1]+z[2]*c[2];op=z[1]*c[2]+z[2]*c[1]
    same=z[1]*sub[1]+z[2]*sub[2];other=z[1]*sub[2]+z[2]*sub[1]
    win=z[0]+.5*B;win2=sub[0]+.5*(sub[1]+sub[2])
    m=W*mask
    return torch.stack([m.sum(),*((m*a).sum() for a in (B,agree,op,B*c[0],B*c[3],same,other,B*sub[0],B*sub[3],win,win2))])

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached()
    T,m=rm.bank(c)
    X=c['q'].cuda();Y=c['g'].cuda()
    Q=rm.embed(X,T[0],m,False);G=rm.embed(Y,T[1],m,False)
    s=torch.from_numpy(r['s']).long().cuda();g=torch.from_numpy(r['g']).long().cuda()
    y=g[s];idx=s.unique()
    rows=[]
    for j in range(25):
        ii=(y==j).nonzero().flatten();jj=idx[g[idx]==j]
        loc=torch.searchsorted(jj,s[ii]);n=loc.bincount()[loc].double()
        W=(loc[:,None]!=loc[None,:])/(9900*n[:,None]*n[None,:])
        assert abs(W.sum()-1)<1.e-12
        a=Q[ii].double();b=G[jj].double();v=a@b.T
        top=[];ids=[]
        for t in a.split(24):
            value,id0=(t[:,None,:]*b[None,:,:]).max(2)
            top.append(value);ids.append(id0)
        peak=torch.cat(top)/v;I=torch.cat(ids)
        four=I[:,loc];di=torch.diagonal(four)
        common=(di[:,None]==di[None,:])&(four==di[:,None])&(four.T==di[:,None])
        both=peak[:,loc]>.5;strong=common&both&both.T&both.diag()[:,None]&both.diag()[None,:]
        origin=X[ii].double()@Y[jj].double().T
        groups=[~common,common&~strong,strong]
        rows.append(torch.stack([compare(v,origin,torch.cat(top),loc,W,mask) for mask in groups]).cpu())
        if j%5==0:print(j,flush=True)
    x=torch.stack(rows).numpy();print(x.mean(0),flush=True)
    np.savez_compressed(io.OUT/'role_concord.npz',x=x,ref=io.sha(io.OUT/'native_support.npz'),
        nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),code=io.sha(__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
