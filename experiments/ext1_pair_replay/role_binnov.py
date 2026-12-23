"""Last-block MLP response to the final attention update on photo CLS."""
from .role_b1trace import io,nt,t,np,wb,normalize
from .role_b1inverse import pv,metric
import os

@t.inference_mode()
def run(k):
    reader=wb.setup();v=reader.visual;last=reader.blocks[-1];r,c=nt.cached();t.set_num_threads(2)
    lab=t.from_numpy(r['g']);y=lab[r['s']];q=c['q'].cuda()
    if k=='B':Q=pv.query(pv.rebuild(*c['W']),q,601,30.)
    else:
        D,T=c['N'].cuda();Q=(100*(q@D.T)).softmax(1)
    h=t.load(io.META/'trace601_g.pt',weights_only=True,mmap=True,map_location='cpu')
    x,R,F=h[:,22:25].cuda().unbind(1)
    def mlp(a):return t.cat([last.mlp(last.ln_2(b.contiguous())) for b in a.split(64)])
    def read(a):return t.cat([normalize(v.ln_post(b.contiguous())@v.proj,dim=1) for b in a.split(64)])
    err=(R+mlp(R)-F).abs().max().item();print('err',err,flush=True);assert err<.001
    prior=mlp(x);perm=t.randperm(prior.size(1),generator=t.Generator().manual_seed(42))
    assert t.allclose(prior.norm(dim=1),prior[:,perm].norm(dim=1))
    res=[]
    for j,A in enumerate((F,R,F-prior,R+prior,F-prior[:,perm])):
        G=read(A)
        if j==0:assert t.equal(G,c['g'].cuda())
        if k=='N':G=(100*(G@T.T)).softmax(1)
        a=t.cat([metric.evaluate.batched_metrics((X@G.T).cpu(),y[64*i:64*i+len(X)],lab,0,100) for i,X in enumerate(Q.split(64))]).numpy()
        if j==0:np.testing.assert_array_equal(a,r[k][:,:2])
        print(j,a.astype(float).mean(0),flush=True);res.append(a);del G
    name='role_'+k.lower()+'innov'
    np.savez_compressed(io.OUT/(name+'.npz'),a=res,err=err,perm=perm.numpy(),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],ev=io.sha(metric.evaluate.__file__),ck=r['ck'],gpu=t.cuda.get_device_name())
if __name__=='__main__':run('B')
