"""Inductive lexical prior from the change of medium. No image statistics."""
from pathlib import Path
import json
from . import native_support as ns, native_ties
from .radial import io,torch,np,metric

def same_ids():
    a=Path(__file__).with_name('native_ids.npy')
    t=io.ROOT/'experiments/fixed_prefix_routing/tokens.json'
    vocab=np.load(a)
    words=json.loads(t.read_bytes())['ids'][0]
    lookup={v[5]:i for i,v in enumerate(words) if len(v)==8}
    # Both prompts have a single-token period and a single EOT after the word.
    return torch.tensor([lookup.get(w,-1) for w in vocab],device='cuda')

def log_density(Z,U,matches):
    out=[]
    count=(len(U)-(matches>=0).long()).double()
    # The query norm cancels in the density ratio.
    c=U.square().sum(1)*(-50.)
    for l in range(0,len(Z),384):
        j=slice(l,l+384);m=matches[j]
        f=100*(Z[j]@U.T)+c
        k=torch.where(m>=0)[0]
        f[k,m[k]]=-torch.inf
        out.append(f.logsumexp(1)-count[j].log())
    return torch.cat(out)

def prior(T,O,same,mode):
    z=(T[0].double()+mode*T[1].double())/(2.**.5)
    u=(O[0].double()+mode*O[1].double())/(2.**.5)
    ids=torch.arange(len(z),device=z.device)
    val=log_density(z,u,same)-log_density(z,z,ids)
    assert torch.isfinite(val).all()
    for k in [0,int((same>=0).nonzero()[0]),len(z)-1]:
        def brute(v,j):
            a=(z[k]-v).square().sum(1)*(-50.)
            a=a[torch.arange(len(a),device=v.device)!=j]
            return a.logsumexp(0)-np.log(len(a))
        torch.testing.assert_close(val[k],brute(u,same[k])-brute(z,k),rtol=0,atol=1.e-9)
    return val.float()

def embed(x,t,lp):
    p=torch.empty((len(x),len(t)),device=x.device)
    for j in range(0,len(x),512):
        p[j:j+512]=(100*(x[j:j+512]@t.T)+lp).softmax(1)
    torch.testing.assert_close(p[:1],(100*(x[:1]@t.T)+lp).softmax(1),rtol=1e-4,atol=1.e-5)
    return p

@torch.inference_mode()
def run():
    io.setup();r,c=native_ties.cached();same=same_ids()
    T=c['N'].cuda();O=c['W'].cuda()
    assert len(T[0])==len(same) and (same>=0).sum()==355
    torch.testing.assert_close(T[:,same>=0],O[:,same[same>=0]],rtol=0,atol=1.e-5)
    bank={k:prior(T,O,same,h) for k,h in [('D',-1),('M',1)]}
    result=dict(overlap=same.cpu().numpy())
    # Scoring uses query and photo images independently. Labels are only for assessment.
    for k,lp in bank.items():
        q=embed(c['q'].cuda(),T[0],lp);g=embed(c['g'].cuda(),T[1],lp)
        print(k,lp.min().item(),lp.max().item(),flush=True)
        result[k]=ns.assess(q,g,torch.as_tensor(r['g']),torch.as_tensor(r['s']))
        result[k+'prior']=lp.cpu().numpy()
        del q,g
    np.savez_compressed(io.OUT/'role_prior.npz',**result,code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),cached=io.sha(native_ties.__file__),ev=io.sha(metric.evaluate.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
