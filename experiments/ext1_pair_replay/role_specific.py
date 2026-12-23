"""Does the held-out contrast alignment distinguish the positive photo of a failed pair?"""
from .radial import io,torch,np
from . import native_ties as nt,redraw_contrast as rc,role_peer as rp,refine_measure as rm,role_exchange as ex

def energies(H,c):
    gallery=c['g'].cuda().T.contiguous()
    n=len(H['R'])
    out=torch.empty((2,n,gallery.size(1)),device='cuda')
    err=0.
    for j in range(0,n,32):
        sl=slice(j,j+32);R=H['R'][sl,:2].cuda().double();U=H['axes'][sl].cuda()
        for v in U.unbind(1):
            V=v[:,None,None,:]
            R=R-((R*V).sum(-1,keepdim=True))*V
        R=R/R.norm(dim=(2,3),keepdim=True)
        e=512*((R.flatten(0,2).float()@gallery).reshape(len(R),2,49,-1)).square().sum(2)
        out[:,sl]=e.transpose(0,1)
        if j%1024==0:
            direct=512*(R[0]@gallery[:,:21].double()).square().sum(1)
            err=max(err,float((direct-e[0,:,:21]).abs().max()))
    print('energy error',err,flush=True)
    assert err<1.e-3
    return out,err

def sample(X,E,g,s,n,seed):
    y=g[s];N=len(s);G=len(g)
    gen=torch.Generator(device='cuda').manual_seed(seed)
    altgen=torch.Generator(device='cuda').manual_seed(seed+10000)
    def rand(k):return torch.rand((k,n),device='cuda',generator=gen,dtype=torch.double)
    def alt(k):return torch.rand((k,n),device='cuda',generator=altgen,dtype=torch.double)
    ids,inv,cnt=torch.unique(s,return_inverse=True,return_counts=True)
    starts=cnt.cumsum(0)-cnt;flat=inv.argsort(stable=True)
    byclass=ids[g[ids].argsort(stable=True)].reshape(25,100)
    assert torch.equal(g[byclass],torch.arange(25,device='cuda')[:,None].expand(25,100))
    freq=torch.bincount(s,minlength=G)
    peers,degree=ex.prepare(s)
    den=torch.arange(1,G+1,device='cuda',dtype=torch.double)
    out=[]
    for k in range(25):
        results=[]
        for q in torch.where(y==k)[0].split(32):
            m=len(q)
            order=X[0,q].argsort(dim=1,descending=True,stable=True)
            yes=(g[order]==k);neg=(~yes).cumsum(1)
            col=order.new_zeros((m,G+1))
            col.scatter_(1,neg*(~yes),order)
            loss=(neg/den)*yes/yes.sum(1)[:,None]
            cdf=loss.cumsum(1);total=loss.sum(1)
            h=torch.searchsorted(cdf.contiguous(),cdf[:,-1:]*rand(m),right=True).clamp(max=G-1)
            p=order.gather(1,h);b=col.gather(1,1+(neg.gather(1,h)*rand(m)).long())
            # Advance exactly the out-of-class sampling stream of role_peer.
            rand(m);rand(m);rand(m)
            a=X[:,q[:,None],p];v=X[:,q[:,None],b]
            ok=(p!=s[q,None])&(freq[s[q,None]]>1)
            persistent=(v[:4]>a[:4]).all(0)&ok
            pair=persistent&(v[4]>=a[4])&(a[5]>v[5])&(a[6]>v[6])
            fail=persistent&(v[4]>=a[4])&(a[5]<=v[5])&(a[6]<=v[6])
            groups=torch.stack([persistent,pair,fail,ok&~persistent],2)
            def choose(src):
                return flat[starts[torch.searchsorted(ids,src.contiguous())]+(alt(m)*freq[src]).long()]
            otherClass=(alt(m)*23).long()
            low=torch.minimum(g[p],g[b]);high=torch.maximum(g[p],g[b])
            otherClass+=(otherClass>=low).long()
            otherClass+=(otherClass>=high).long()
            outClass=choose(byclass[otherClass,(alt(m)*100).long()])
            assert ((y[outClass]!=k)&(y[outClass]!=g[b])|~ok).all()
            pos1=torch.searchsorted(byclass[k].contiguous(),s[q])
            pos2=torch.searchsorted(byclass[k].contiguous(),p.contiguous())
            pos2=torch.where((byclass[k,pos2.clamp_max(99)]==p)&(pos2!=pos1[:,None]),pos2,100)
            t=(alt(m)*(99-(pos2<100).long())).long()
            t+=(t>=torch.minimum(pos1[:,None],pos2)).long()
            t+=(t>=torch.maximum(pos1[:,None],pos2)).long()
            sameClass=choose(byclass[k,t])
            assert ((s[sameClass]!=s[q,None])&(s[sameClass]!=p)).all()
            one=torch.ones((m,n),device='cuda',dtype=torch.double)
            vals=[one]
            for scores in E:
                for cand in [q[:,None],peers[q,None,:].long(),sameClass,outClass]:
                    if cand.ndim==2:
                        z=scores[cand,p]-scores[cand,b]
                        win=.5+.5*z.sign().double()
                    else:
                        z=scores[cand,p[:,:,None]]-scores[cand,b[:,:,None]]
                        valid=cand>=0
                        win=((.5+.5*z.sign())*valid).sum(2).double()/degree[q,None].clamp_min(1)
                        z=(z.double()*valid).sum(2)/degree[q,None].clamp_min(1)
                    vals.extend([win,z.double()])
            L=torch.stack(vals,2)
            weighted=(groups.double().transpose(1,2)@L)/n
            results.append((weighted*total[:,None,None]).sum(0))
        out.append(torch.stack(results).sum(0))
        if k%8==0:print(seed,k,out[-1][:2,:3],flush=True)
    return torch.stack(out).cpu().numpy()

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3)
    r,c=nt.cached();T,mu=rm.bank(c)
    parent=io.OUT/'role_peer.npz';prior=np.load(parent)
    axes=io.OUT/'redraw_contrast.npz';raw=np.load(axes)
    assert prior['code']==io.sha(rp.__file__) and raw['code']==io.sha(rc.__file__)
    path=io.META/'redraw_contrast_q.pt'
    assert io.sha(path)==raw['features']
    H=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
    X=rp.table(c,T,mu,r)
    torch.cuda.empty_cache()
    E,err=energies(H,c)
    g=torch.from_numpy(r['g']).long().cuda();s=torch.from_numpy(r['s']).long().cuda()
    out=np.stack([sample(X,E,g,s,int(prior['n']),int(seed)) for seed in prior['seeds']])
    np.testing.assert_allclose(out[:,:,:,0],prior['x'][:,:,:,0],rtol=0,atol=1e-7)
    print(out.sum(1)[:,:,:3]*100/len(s),flush=True)
    np.savez_compressed(io.OUT/'role_specific.npz',x=out,err=err,code=io.sha(__file__),
        nt=io.sha(nt.__file__),ex=io.sha(ex.__file__),prior=io.sha(parent),axes=io.sha(axes),
        ref=io.sha(io.OUT/'native_support.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
