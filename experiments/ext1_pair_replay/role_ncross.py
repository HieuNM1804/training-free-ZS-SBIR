from .role_nfactor import io,torch as t,np,metric,cached,rebuild,F
from . import role_nfactor as nf

@t.inference_mode()
def run():
    io.setup();t.set_num_threads(3);r,c=cached();m=rebuild(*c['N'])
    raw=c['q'].cuda();q=F.normalize(raw.double(),dim=1)
    for v in (m.domain,m.common):q=F.normalize(q-(q@v)@v.T,dim=1)
    q=F.normalize((q@m.input_basis)*m.input_scale,dim=1)
    G=c['g'].cuda();T=c['N'].cuda();Y=(100*(G@T[1].T)).softmax(1)
    g=t.from_numpy(r['g']);y=g[r['s']];out=[]
    for j in range(0,len(q),64):
        h=slice(j,j+64);row=[]
        for p in [(30*(q[h]@m.atoms.T)).softmax(1),(100*(raw[h]@T[0].T)).softmax(1)]:
            b=F.normalize(p.double()@m.output_atoms,dim=1).float()
            for a in [b@G.T,p.float()@Y.T]:
                row.append(t.cat([metric.evaluate.batched_metrics(a.cpu(),y[h],g,u,k) for u,k in [(0,100),(200,200)]],1))
        out.append(t.stack(row,1))
    x=t.cat(out).double();print(x.mean(0));v=np.load(io.OUT/'role_nfactor.npz');err=np.array([np.abs(x[:,j,:2].numpy()-w).max() for j,w in [(0,v['x']),(3,r['N'][:,:2])]])
    sums=t.zeros(25,4,4,dtype=t.double).index_add_(0,y.long(),x)
    np.savez_compressed(io.OUT/'role_ncross.npz',sums=sums.numpy(),err=err,code=io.sha(__file__),base=io.sha(nf.__file__),ref=io.sha(io.OUT/'role_nfactor.npz'),ev=io.sha(metric.evaluate.__file__),seed=42,gpu=t.cuda.get_device_name())
if __name__=='__main__':run()
