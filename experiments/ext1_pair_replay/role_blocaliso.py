from .role_b1trace import io,nt,t,np,wb,pv,normalize,inv
from .role_b1inverse import metric
from scipy.optimize import isotonic_regression
from pathlib import Path
import os

def project(p,a,full=False):
    i=(a if full else p).argsort(dim=1,descending=True,stable=True)
    v=p.gather(1,i).double();x=a.gather(1,i)
    if full:
        b=t.tensor(np.stack([isotonic_regression(row,increasing=False).x for row in v.cpu().numpy()]),device=v.device)
    else:
        g=t.ones_like(i);g[:,1:]=(x[:,1:]<=x[:,:-1]);g=g.cumsum(1)-1
        total=t.zeros_like(v).scatter_add_(1,g,v);count=t.zeros_like(v).scatter_add_(1,g,t.ones_like(v))
        b=(total/count.clamp_min(1)).gather(1,g)
        assert ((x[:,1:]<=x[:,:-1])|(b[:,1:]==b[:,:-1])).all()
    assert (b[:,1:]<=b[:,:-1]).all() and (b.sum(1)-v.sum(1)).abs().max()<1e-9
    return t.zeros_like(p).scatter_(1,i,b.to(p.dtype))

@t.inference_mode()
def run(k):
    v=wb.setup().visual;r,c=nt.cached();B=k=='B';t.set_num_threads(2)
    h=t.load(io.META/'trace601_q.pt',weights_only=True,mmap=True,map_location='cpu')
    q,g=[c[z].cuda() for z in 'qg'];lab=t.from_numpy(r['g']);y=lab[r['s']]
    if B:m=pv.rebuild(*c['W']);G=g
    else:D,T=c['N'].cuda();G=(100*(g@T.T)).softmax(1)
    def read(u):return inv.source(m,u) if B else 100*(u@D.T)
    P=read(q).softmax(1);perm=t.as_tensor(np.random.default_rng(42).permutation(P.size(1)),device=q.device)
    allrows=[];changes=[]
    for i in range(0,len(q),64):
        j=slice(i,i+64);p=P[j];rows=[];z=[]
        u,w=[read(normalize(v.ln_post(h[j,s].cuda())@v.proj,dim=1)) for s in (22,23)]
        a=w-u
        for l,b in enumerate([p,project(p,a,True),project(p,a),project(p,a[:,perm])]):
            X=(normalize(b@m.output_atoms,dim=1).float() if l else pv.query(m,q[j],601,30.)) if B else b
            rows.append(metric.evaluate.batched_metrics((X@G.T).cpu(),y[j],lab,0,100));z.append((p-b).abs().sum(1).cpu()/2)
        allrows.append(t.stack(rows,1));changes.append(t.stack(z,1))
    A=t.cat(allrows).numpy();print(k,A.mean(0));assert abs(A[:,0]-r[k][:,:2]).mean(0).max()<1.e-6
    name='role_'+k.lower()+'localiso'
    np.savez_compressed(io.OUT/(name+'.npz'),a=A,z=t.cat(changes).numpy(),dev=os.environ['CUDA_VISIBLE_DEVICES'],code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),ck=r['ck'],ev=r['ev'],gpu=t.cuda.get_device_name(),caller=io.sha(Path(__file__).with_name(name+'.py')))

if __name__=='__main__':run('B')
