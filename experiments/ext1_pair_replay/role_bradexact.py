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
    for key in ('BW' if k=='B' else 'N'):
        T=c['N' if key=='N' else 'W'].cuda();m=pv.rebuild(*c['W']) if key=='B' else None
        s=t.stack([gain(T[i],L,m) for i in range(1 if m else 2)])
        assert t.isfinite(s).all() and s.min()>0
        save[key+'s']=s.cpu().numpy();perm=np.random.default_rng(42).permutation(len(T[0]))
        def encode(side):
            x=c['qg'[side]].cuda()
            if m and side:return [x.cpu()]
            h=s[side,1];out=[[] for _ in range(4)]
            clean=None if m else 100*(x@T[side].T)
            for offset,b in enumerate(x.split(128 if m else 512)):
                z=source(m,b) if m else 100*(b@T[side].T)
                u=adjust(z,h.to(z));v=u.softmax(1)
                if not m:z=clean[offset*512:offset*512+len(b)]
                w=z.softmax(1)
                i=z.argsort(dim=1,descending=True,stable=True);j=u.argsort(dim=1,descending=True,stable=True)
                for k0,a in enumerate([w,t.empty_like(w).scatter_(1,j,w.gather(1,i)),t.empty_like(v).scatter_(1,i,v.gather(1,j)),v]):
                    out[k0].append((normalize(a@m.output_atoms,dim=1).float() if m else a).cpu())
            return [t.cat(a) for a in out]
        A=encode(0);B=encode(1)
        if m:A[0]=pv.query(m,c['q'].cuda(),601,30.).cpu()
        for j in range(4):
            sides=['q'] if m or j==0 else ['q','g','both']
            for side in sides:
                Q=A[0 if side=='g' else j].cuda();G=B[0 if side=='q' else j].cuda()
                a=t.cat([metric.evaluate.batched_metrics((x@G.T).cpu(),y[64*i:64*i+len(x)],g,0,100) for i,x in enumerate(Q.split(64))]).numpy()
                if j==0:np.testing.assert_array_equal(a,r[key][:,:2])
                save[key+str(j)+side]=a;print(key,j,side,a.astype(float).mean(0),flush=True)
                del Q,G
        del A,B
    name='role_'+k.lower()+'radexact'
    np.savez_compressed(io.OUT/(name+'.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),caller=io.sha(Path(__file__).with_name(name+'.py')),ck=io.visual.CHECKPOINT_SHA,ev=io.sha(metric.evaluate.__file__),**save)
if __name__=='__main__':run('B')
