"""Estimate word attraction from the fixed text bank only, with self matches removed."""
from .role_b1trace import io,nt,t,np,wb,normalize
from .role_b1inverse import pv,metric,source
import os

@t.inference_mode()
def run(k):
    wb.setup();r,c=nt.cached();t.set_num_threads(2)
    B=k=='B';D,T=c['W' if B else 'N'].cuda();K=len(T)
    if B:model=pv.rebuild(*c['W'])
    def logits(x):return source(model,x) if B else 100*(x@D.T)
    H=t.zeros((2,K),device='cuda',dtype=t.double)
    for i,x in enumerate(T.split(256)):
        l=logits(x);j=t.arange(len(x),device='cuda')
        H[1]+=l.softmax(1).sum(0,dtype=t.double)
        l[j,i*256+j]=-t.inf
        H[0]+=l.softmax(1).sum(0,dtype=t.double)
    assert (H.sum(1)-K).abs().max()<.002
    perm=t.randperm(K,generator=t.Generator().manual_seed(42));q=c['q'].cuda();G=c['g'].cuda()
    if not B:G=(100*(G@T.T)).softmax(1)
    lab=t.from_numpy(r['g']);y=lab[r['s']];rows=[];means=[]
    L=logits(q)
    for j,h in enumerate([H[0]*0,H[0],H[0,perm],H[1]]):
        W=(L-h.log1p().to(L.dtype)).softmax(1);means.append(W.mean(0,dtype=t.double).cpu().numpy())
        if B:
            Q=normalize(W@model.output_atoms,dim=1).float()
            if j==0:
                ref=pv.query(model,q,601,30.);assert (ref-Q).abs().max()<1e-6;Q=ref
        else:Q=W
        m=t.cat([metric.evaluate.batched_metrics((x@G.T).cpu(),y[64*i:64*i+len(x)],lab,0,100) for i,x in enumerate(Q.split(64))]).numpy()
        if j==0:np.testing.assert_array_equal(m,r[k][:,:2])
        rows.append(m);print(k,j,m.astype(float).mean(0),flush=True);del W,Q
    name='role_'+k.lower()+'texthub'
    np.savez_compressed(io.OUT/(name+'.npz'),a=rows,H=H.cpu().numpy(),means=means,perm=perm.numpy(),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],ev=io.sha(metric.evaluate.__file__),ck=r['ck'],gpu=t.cuda.get_device_name())
if __name__=='__main__':run('B')
