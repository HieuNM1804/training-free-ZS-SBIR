from .role_b1trace import io,nt,t,np,wb,normalize
from .role_b1inverse import metric
from pathlib import Path
import os

@t.inference_mode()
def run(k):
    v=wb.setup().visual;r,c=nt.cached();t.set_num_threads(2)
    g=t.from_numpy(r['g']);y=g[r['s']];q=c['q'].cuda()
    h=t.load(io.META/'trace601_g.pt',weights_only=True,mmap=True,map_location='cpu')
    U=t.cat([normalize(v.ln_post(b.cuda())@v.proj,dim=1) for b in h[:,23].split(64)])
    D,T=c[k].cuda();Q=(100*(q@D.T)).softmax(1)
    V=c['g'].cuda();photo_states=[U,V];n=[];errs=[];ln=v.ln_post
    for j in range(2):
        b=h[:,23+j].cuda().double();b=b-b.mean(1,keepdim=True)
        sd=(b.square().mean(1,keepdim=True)+ln.eps).sqrt()
        z=(ln.weight.double()*b+ln.bias.double()*sd)@v.proj.double()
        errs.append(float((normalize(z,dim=1)-photo_states[j]).abs().max()));n.append(z.norm(dim=1,keepdim=True))
    assert max(errs)<1.e-5
    ent=[];res=[]
    for j,l in ((0,0),(0,1),(1,0),(1,1)):
        F=photo_states[j]*(n[j]/n[l]).float()
        assert F.shape==(17100,512)
        R=(100*(F@T.T)).softmax(1)
        ent.append(t.cat([t.special.entr(u.double()).sum(1) for u in R.split(128)]).cpu().numpy())
        z=[]
        for i,X in enumerate(Q.split(64)):
            z.append(metric.evaluate.batched_metrics((X@R.T).cpu(),y[i*64:i*64+len(X)],g,0,100))
        del R
        res.append(t.cat(z).numpy());print(j,res[-1].astype(float).mean(0),flush=True)
    np.testing.assert_array_equal(r[k][:,:2],res[3]);name='role_'+('b' if k=='W' else 'n')+'readnorm'
    np.savez_compressed(io.OUT/(name+'.npz'),a=res,n=t.cat(n,1).cpu().numpy(),err=errs,H=ent,code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],ev=io.sha(metric.evaluate.__file__),ck=r['ck'],gpu=t.cuda.get_device_name())
if __name__=='__main__':run('W')
