"""Directional calibration. https://proceedings.mlr.press/v139/zhao21c.html and https://proceedings.mlr.press/v139/radford21a.html"""
import os
from pathlib import Path
from .role_b1inverse import io,t,np,pv,normalize,source,nt,metric
from .role_writebind import setup

def adjust(x,s):
    l=x-x.mean(1,True);q=l/s;q=q-q.mean(1,True)
    return normalize(q,dim=1)*l.norm(dim=1,keepdim=True)

def gain(T,L,m):
    w=T.double()
    if m:
        w=(m.atoms*m.input_scale)@m.input_basis.T
        for U in (m.common,m.domain):w=w-(w@U)@U.T
    w=w-w.mean(0);v=(w@L.T).norm(dim=1)
    return t.stack([v/w.norm(dim=1),v])

@t.inference_mode()
def run(k):
    v=setup().visual;r,c=nt.cached();t.set_num_threads(2)
    P=v.ln_post.weight.double()[:,None]*v.proj.double();L=P-P.mean(0)
    g=t.from_numpy(r['g']);y=g[r['s']];save={}
    for key in ('W' if k=='B' else 'N'):
        T=c['N' if key=='N' else 'W'].cuda();m=pv.rebuild(*c['W']) if key=='B' else None
        s=t.stack([gain(T[i],L,m) for i in range(1 if m else 2)])
        assert t.isfinite(s).all() and s.min()>0
        save[key+'s']=s.cpu().numpy();perm=np.random.default_rng(42).permutation(len(T[0]))
        def encode(side):
            x=c['qg'[side]].cuda()
            if m and side:return [x.cpu()]
            h=s[side,1];out=[[] for _ in range(2)]
            clean=None if key!='W' else 100*(x@T[side].T)
            for offset,b in enumerate(x.split(128 if m else 512)):
                z=source(m,b) if m else 100*(b@T[side].T)
                u=adjust(z,h.to(z));v=u.softmax(1)
                if key=='W':z=clean[offset*512:offset*512+len(b)]
                w=z.softmax(1)
                i=z.argsort(dim=1,descending=True,stable=True);j=u.argsort(dim=1,descending=True,stable=True)
                for k0,a in enumerate([w,t.empty_like(w).scatter_(1,j,w.gather(1,i))]):
                    out[k0].append((normalize(a@m.output_atoms,dim=1).float() if m else a).cpu())
            return [t.cat(a) for a in out]
        A=encode(0);B=encode(1)
        rows=[];G=B[0].cuda();D=B[1].cuda()
        for i in range(0,len(y),64):
            sl=slice(i,i+64);x=(A[0][sl].cuda()@G.T).cpu();z=(A[1][sl].cuda()@D.T).cpu()
            pos=y[sl,None]==g[None];delta=z.double()-x.double()
            # Affine scale controls are calculated only here in the evaluator.
            def canonical(u):return ((u+1.)*.5).clamp(min=t.finfo(u.dtype).eps,max=1.).double()
            x,z=canonical(x),canonical(z)
            xc=x.mean(1,True);zc=z.mean(1,True)
            ratio=x.std(1,keepdim=True)/z.std(1,keepdim=True)
            assert t.isfinite(ratio).all() and (ratio>0).all()
            def ap(s):
                # Common rescaling of both halves after applying canonical rounding, avoids clipping.
                assert s.abs().max()<32
                return metric.evaluate.batched_metrics(s/32,y[sl],g,0,100)[:,0]
            x0=ap(x);z0=ap(z);cols=[x0,z0]
            for h in [z-zc+xc,(z-zc)*ratio+xc]:
                cols.extend([ap(t.where(pos,h,x)),ap(t.where(pos,x,h)),ap(h)])
            assert t.equal(cols[1],cols[4]) and t.equal(cols[1],cols[7])
            np.testing.assert_array_equal(x0.numpy(),r[key][sl,0])
            rows.append(t.stack(cols,1))
        mat=t.cat(rows).numpy();np.testing.assert_array_equal(mat[:,0],r[key][:,0]);save[key]=mat
        print(key,mat.mean(0),flush=True)
    name='role_'+k.lower()+'radround'
    np.savez_compressed(io.OUT/(name+'.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),caller=io.sha(Path(__file__).with_name(name+'.py')),ck=io.visual.CHECKPOINT_SHA,ev=io.sha(metric.evaluate.__file__),**save)
if __name__=='__main__':run('B')
