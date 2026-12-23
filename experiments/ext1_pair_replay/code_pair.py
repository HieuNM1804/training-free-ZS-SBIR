"""Post-feature source matching. Every source and every sketch contributes."""
from .radial import io,torch,np,extract,freeze
from . import native_ties as nt,refine_measure as rm,radial

def measure(S,loc):
    # S has all 100 original sources of one class as columns.
    assert S.size(1)==100 and loc.bincount().min()>0
    signed=S.gather(1,loc[:,None])-S
    n=loc.bincount()[loc].double()
    weights=(1/n)/100
    a=signed[:,loc]
    both=a+a.T
    wr=(loc[:,None]!=loc[None,:])/(n[:,None]*n[None,:]*9900)
    single=((signed.sign().sum(1)/99)*weights).sum()
    pair=(both.sign()*wr).sum()
    T=(S==S.gather(1,loc[:,None])).sum(1)
    top=((signed.min(1).values==0)*weights/T).sum()
    avg=(signed.sum(1)/99*weights).sum()
    assert abs((both*wr).sum()*.5-avg)<1e-10
    return torch.stack([.5+.5*single,.5+.5*pair,top,avg])

def summarize(S,r,logs=False):
    s=torch.from_numpy(r['s']).long().to(S.device)
    g=torch.from_numpy(r['g']).long().to(S.device)
    idx=s.unique();y=g[s]
    assert S.shape==(14179,2500) and idx.numel()==2500
    rows=[]
    for j in range(25):
        m=y==j;v=g[idx]==j;loc=torch.searchsorted(idx[v],s[m])
        x=S[m][:,v]
        rows.append(measure(x.log() if logs else x,loc))
    return torch.stack(rows).cpu().numpy()

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached()
    s=torch.from_numpy(r['s']).long();idx=s.unique()
    # Restrict to the matching task only after independent encoding.
    ij=torch.triu_indices(512,512,device='cuda')
    scale=(1+(ij[0]!=ij[1]).double()).sqrt()
    bank=torch.empty((len(idx),len(scale)),device='cuda')
    for l,_,z,photo in extract('photo',ij,scale,'R'):
        mask=(idx>=l)&(idx<l+len(z))
        if mask.any():bank[mask]=z[idx[mask]-l]
    print('R bank',len(bank),flush=True)
    S=torch.empty(len(s),len(idx),device='cuda',dtype=torch.double)
    for l,_,q,sketch in extract('sketch',ij,scale,'R'):
        for t in range(0,len(bank),384):
            S[l:l+len(q),t:t+384]=q.double()@bank[t:t+384].double().T
        if l%4096==0:print(l,flush=True)
    R=summarize(S,r)
    del bank,S,q,z
    T,mu=rm.bank(c)
    Q=rm.embed(c['q'].cuda(),T[0],mu,False);G=rm.embed(c['g'].cuda(),T[1],mu,False)
    Z=Q.double()@G[idx].double().T
    assert Z.min()>0
    out={'R':R,'z':summarize(Z,r),'logz':summarize(Z,r,True)}
    width=0.;changes=[]
    for k,order in [('h',1),('u',2)]:
        q=Q.double();p=G[idx].double()
        aq=q.norm(p=order,dim=1,keepdim=True);ap=p.norm(p=order,dim=1,keepdim=True)
        X=(q/aq)@(p/ap).T
        err=(X.log()+aq.log()+ap.T.log()-Z.log()).abs().max()
        width=max(width,float(err))
        out[k]=summarize(X,r);out['log'+k]=summarize(X,r,True)
        changes.append(np.max(abs(out['log'+k][:,1]-out['logz'][:,1])))
        del q,p,aq,ap,X
    print({k:v.mean(0) for k,v in out.items()},width,changes,flush=True)
    np.savez_compressed(io.OUT/'code_pair.npz',**out,width=width,change=changes,photo=photo,sketch=sketch,
        ref=io.sha(io.OUT/'native_support.npz'),nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),
        radial=io.sha(radial.__file__),code=io.sha(__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
