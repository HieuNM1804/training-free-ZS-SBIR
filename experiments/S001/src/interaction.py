"""Match counterfactual feature changes, one sketch to each photo, independently."""
from pairmetrics import *

def tangent(dx,u):
    return F.normalize(dx-(dx*u[:,None]).sum(-1,keepdim=True)*u[:,None],dim=-1)

def match(qv,pv,p):
    q=qv[:,0];c,r,z,l=qv[:,1:].chunk(4,1);a,b=pv.chunk(2,1)
    dx=r-c;dy=b-a;B=q@p.T
    def interactions(x,y):
        return (x.flatten(0,1)@y.flatten(0,1).T).view(len(q),8,len(p),8).transpose(1,2)
    def cover(M):return M.amax(3).mean(2)
    # Eight sketch deletions match independently. No photo region is mandatory.
    X=tangent(dx,q);Y=tangent(dy,p);M=interactions(X,Y)
    f=cover(M);v=M.amax(2).mean(2);spread=(dx@p.T).abs().mean(1)
    yield 'fp',B
    yield 'spread',B+spread
    yield 'raw',B+cover(interactions(dx,dy))
    yield 'tangent',B+f
    yield 'only',f
    yield 'reverse_cover',B+v
    yield 'bidirectional',B+(f+v)*.5
    yield 'mean',B+M.mean((2,3))
    yield 'negative',B+cover(-M)
    yield 'unpaired_basis',B+cover(interactions(X,Y.roll(173,2)))
    yield 'local_q',B+cover(interactions(tangent(r-l,q),Y))
    yield 'random_q',B+cover(interactions(tangent(r-z,q),Y))
    yield 'periodic_p',B+cover(interactions(X,tangent(p[:,None]-b,p)))
    yield 'tile_p',B+cover(interactions(X,tangent(p[:,None]-a,p)))
    yield 'avg_aug',F.normalize((q+8*(c.mean(1)+r.mean(1)))/17)@F.normalize((p+16*pv.mean(1))/17).T
    yield 'spread_both',B+spread+(q@dy.flatten(0,1).T).view(len(q),len(p),8).abs().mean(2)
    yield 'spread_interact',B+spread+f
    yield 'weighted',B+(M.amax(3)*(dx@p.T).transpose(1,2).softmax(2)).sum(2)

@t.inference_mode()
def run(split):
    while not Path('responses.done').exists():time.sleep(4)
    t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False
    m,l,p,src=metadata();ix=np.load('asym-meta.npz')['indices'];u=l[ix];o=src[ix]
    q=readfeat('q_response');g=readfeat('p_response');b=readfeat('p_fp');assert t.isfinite(g).all()
    ref=q[:,0]@b.T;hn,hp=pairs(ref,u,p,o);out={};t.cuda.synchronize();one=time.monotonic();parts={}
    for j in range(0,len(q),24):
        for key,s in match(q[j:j+24],g,b):parts.setdefault(key,[]).append(s.cpu())
    seconds=time.monotonic()-one;log('scoring',seconds);two=time.monotonic()
    for key,li in parts.items():
        s=t.cat(li).cuda();assert t.isfinite(s).all();a=assess(split,s,u,p,o,hn,hp);indices,exact=ref_eval(s,u,p,split)
        assert np.abs(a[indices,:2]-exact).max()<.0002
        out[key]=a;log(key,a[:,:2].mean(0))
    assert np.abs(np.load('asym.npz')['abs'][:,0]-out['spread'][:,0]).mean()<.005
    np.savez_compressed('interaction.npz',**out,seconds=seconds,evaluate=time.monotonic()-two,peak=t.cuda.max_memory_allocated(),ix=ix);log('done')
if __name__=='__main__':run(sys.argv[1])
