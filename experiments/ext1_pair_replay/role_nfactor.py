"""B1 with a single full native vocabulary. Same text geometry, no truncation."""
from types import SimpleNamespace
from .radial import io,torch,np,metric
from .native_ties import cached
from torch.nn import functional as F

def rebuild(sketch,photo,device="cuda"):
    # Match baseline/clip-text601-k8-sum, baselines/text601_k8_sum/geometry.py.
    # The beta-30 query consumes the text geometry only. Transport is never used.
    x,y = sketch.double().cpu(),photo.double().cpu()
    assert x.shape==y.shape==(32875,512)
    def top(a,n):
        return torch.linalg.svd(a,full_matrices=False).Vh[:n].T.contiguous()
    def exclude(a,q):
        return F.normalize(a-(a@q)@q.T,dim=1)
    def geometry(a,power):
        _,s,v = torch.linalg.svd(a,full_matrices=False)
        spec = s.square()/len(a)
        return v.T.contiguous(),(spec+.1*spec.max()).pow(power)
    domain = top(x-y,4)
    x = exclude(x,domain)
    common = top(x,1)
    x = exclude(x,common)
    inp,alpha = geometry(x,-.125)
    atoms = F.normalize((x@inp)*alpha,dim=1)
    target = exclude(y,top(y,2))
    out,beta = geometry(target,-.5)
    fields = dict(domain=domain,common=common,input_basis=inp,input_scale=alpha,
                  atoms=atoms,target=target,output_basis=out,output_scale=beta)
    b = SimpleNamespace(**{k:v.to(device) for k,v in fields.items()})
    b.output_atoms = ((b.target@b.output_basis)*b.output_scale)@b.output_basis.T
    return b


@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=cached();m=rebuild(*c['N'])
    q=F.normalize(c['q'].cuda().double(),dim=1)
    for v in (m.domain,m.common):q=F.normalize(q-(q@v)@v.T,dim=1)
    q=F.normalize((q@m.input_basis)*m.input_scale,dim=1)
    feats=[]
    for a in q.split(256):
        w=(30*(a@m.atoms.T)).softmax(1)
        t=F.normalize(((w@m.target@m.output_basis)*m.output_scale)@m.output_basis.T,dim=1)
        torch.testing.assert_close(t,F.normalize(w@m.output_atoms,dim=1),rtol=0,atol=1e-10)
        feats.append(t.float())
    G=c['g'].cuda();g=torch.from_numpy(r['g']); y=g[r['s']];rows=[]
    for i,Q in enumerate(torch.cat(feats).split(64)):
        s=(Q@G.T).cpu();labels=y[i*64:i*64+len(Q)]
        a=metric.evaluate.batched_metrics(s,labels,g,0,100)
        if i%64==0:
            b=metric.metrics.evaluate_batch(list(zip(s,labels,strict=True)),g,0,100)
            torch.testing.assert_close(a,b,atol=1e-6,rtol=0)
        rows.append(a)
    x=torch.cat(rows).numpy();print(x.mean(0,dtype=float))
    np.savez_compressed(io.OUT/'role_nfactor.npz',x=x,code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),ck=r['ck'],cache=r['cache'],ev=io.sha(metric.evaluate.__file__),gpu=torch.cuda.get_device_name(),seed=42)
if __name__=='__main__':run()
