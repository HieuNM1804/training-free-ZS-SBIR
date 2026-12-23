"""Test the same-source control on the two-way error pairs. Ext-1 only."""
from .role_bridge import io,nt,np,torch,rm,Path
from . import role_bridge as rb,role_quadpath as qp
@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==r['ck'];reader=io.visual.VisualReadouts(ck)
    assert not any(w.requires_grad for w in reader.visual.parameters())
    X=rb.states(reader,'sketch',io.paths()[0],c['q']);del reader
    g=c['g'].cuda();G=rm.embed(g,T[1],mu,False)
    def score(x):
        Q=rm.embed(x,T[0],mu,False)
        return torch.cat([u@G.T for u in Q.split(64)])
    K=score(X[0,1]);labels=torch.from_numpy(r['g']).long();s=torch.from_numpy(r['s']).long();y=labels[s]
    rng=np.random.default_rng(42);p,n,a,b,total=qp.draw(((K+1)*.5).cpu(),y,labels,rng)
    src=s.cuda();num=src.bincount();order=src.argsort(stable=True);off=num.cumsum(0)-num
    ok=(num[src[a[0]]]>1)&(num[src[b[0]]]>1)
    def other(q):
        m=num[src[q]];u=off[src[q]];j=(torch.as_tensor(rng.random(len(q)),device='cuda')*(m-1)).long()
        v=order[u+j+((u+j)>=order.argsort()[q]).long()];assert (v!=q).all() and (src[v]==src[q]).all();return v
    def extend(x):return torch.stack([x[0,ok],other(x[0,ok]),x[1,ok]])
    i,j=extend(a),extend(b);p,n=p[ok],n[ok];h,k=labels.cuda()[p],labels.cuda()[n]
    def test(L):
        u=L[i,p]-L[i,n];v=L[j,n]-L[j,p]
        z=torch.stack([.5+.5*(u+v).sign(),((u>0)&(v>0)).float()],2).double()
        return torch.stack([z[:,(h!=l)&(k!=l)].mean(1) for l in range(-1,25)]).cpu().numpy()
    vals=[]
    for x in [X[0,0],X[0,1],X[1,0]]:
        vals.append([test(x.double()@g.double().T),test(score(x).double().log())]);print(len(vals),flush=True)
    np.savez_compressed(io.OUT/'role_quadsibling.npz',a=np.array(vals),count=len(p),total=total,code=io.sha(__file__),qp=io.sha(qp.__file__),rb=io.sha(rb.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
