"""Loss-weighted two-query tests. No changes to ranking."""
from .radial import io,torch,np,metric
from . import role_preference as rp,native_ties as nt,refine_measure as rm

def sample(X,g,s,n,seed,log=False):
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
    den=torch.arange(1,G+1,device='cuda',dtype=torch.double)
    out=[]
    for k in range(25):
        results=[]
        for q in torch.where(y==k)[0].split(32):
            m=len(q)
            raw=X[q].cpu();z=((1+raw)*.5).clamp(min=torch.finfo(raw.dtype).eps,max=1)
            order=z.topk(G,1,sorted=True).indices.cuda()
            yes=(g[order]==k);neg=(~yes).cumsum(1)
            col=order.new_zeros((m,G+1))
            col.scatter_(1,neg*(~yes),order)
            loss=(neg/den)*yes/yes.sum(1)[:,None]
            cdf=loss.cumsum(1);total=loss.sum(1)
            h=torch.searchsorted(cdf.contiguous(),cdf[:,-1:]*rand(m),right=True).clamp(max=G-1)
            h=torch.where(total[:,None]>0,h,yes.long().argmax(1,keepdim=True))
            p=order.gather(1,h);b=col.gather(1,1+(neg.gather(1,h)*rand(m)).long())
            ok=total[:,None]>0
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
            # A column for each possible negative source, except b itself.
            loc=byclass.new_full((G,),100);loc[byclass]=torch.arange(100,device='cuda')
            t=(alt(m)*(100-(loc[b]<100).long())).long();t+=(t>=loc[b]).long()
            negClass=choose(byclass[g[b],t]);assert (s[negClass]!=b).all()
            def val(a):return a.double().log() if log else a.double()
            def diff(idx):return val(X[idx,p])-val(X[idx,b])
            M=diff(q[:,None]); assert log or ((M<1.5e-7)|~ok).all()
            U=[diff(r) for r in (negClass,outClass,sameClass)]
            win=lambda v:.5+.5*v.sign()
            tie=(z.cuda().gather(1,p)==z.cuda().gather(1,b))
            vals=[torch.ones_like(M)]+[win(M-u) for u in U]+[win(-u) for u in U]
            vals.extend([(M<0).double(),(M==0).double(),(M>0).double(),tie.double(),win(U[-1])])
            a=torch.stack(vals,2)*total[:,None,None]/n
            results.append(torch.stack([a.sum(1),(a*(h<200)[:,:,None]).sum(1)],1).sum(0))
        out.append(torch.stack(results).sum(0))
    return torch.stack(out).cpu().numpy()

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);ref,c=nt.cached();T,mu=rm.bank(c)
    g=torch.as_tensor(ref['g']).long();s=torch.as_tensor(ref['s']).long();y=g[s]
    rows=[];errs=[];mins=[];ap=[]
    for tag in ['R','z']:
        X=torch.empty((len(y),len(g)),device='cuda');i=0;A=[]
        for v in rp.scores(tag,c,T,mu):
            ix=slice(i,i+len(v));X[ix]=v;i+=len(v)
            A.append(metric.evaluate.batched_metrics(v.cpu(),y[ix],g,0,100)[:,0].double())
        assert i==len(y);a=torch.cat(A);ap.append(a.mean().item())
        mins.append(X.min().item());assert tag!='z' or mins[-1]>0
        print(tag,mins[-1],ap[-1],flush=True)
        target=torch.zeros(25,dtype=torch.double).index_add_(0,y,1-a).numpy()
        for use_log in ([False,True] if tag=='z' else [False]):
            z=np.stack([sample(X,g.cuda(),s.cuda(),512,j,use_log) for j in [42,43]])
            errs.append(abs(target-z[:,:,0,0]).max());print(tag,use_log,z.mean(0).sum(0)[0],errs[-1],flush=True)
            assert errs[-1]<.001
            rows.append(z)
        del X
    np.savez_compressed(io.OUT/'role_apalone.npz',rows=rows,errs=errs,mins=mins,ap=ap,n=y.bincount().numpy(),code=io.sha(__file__),pref=io.sha(rp.__file__),rm=io.sha(rm.__file__),ref=io.sha(io.OUT/'native_support.npz'),ev=io.sha(metric.evaluate.__file__),ck=ref['ck'],gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
