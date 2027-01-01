"""Two lexical addresses per photo. Labels enter only after packing."""
from word_geometry import load_words
from selcore import save,init
from cond_grade import interval,measure
from ce_read import context
from gallery import paths
import numpy as np
import torch as t


def post(x,T):
    return ((90*x)@T.T).softmax(1)


def local(g,T,k=200):
    p=post(g,T)
    ids=context(g,k)
    W=t.zeros((len(g),len(g)),device=g.device).scatter_(1,ids,1/k)
    m=t.empty_like(p)
    for i in range(0,len(g),768):
        m[i:i+768]=W[i:i+768]@p
    return p,m


def build(p,m):
    first,groups,count=m.argmax(1).unique(sorted=True,return_inverse=True,return_counts=True)
    seed=first[groups]
    means=t.zeros((len(first),p.size(1)),device=p.device).index_add_(0,groups,p)
    own=p.topk(2,1).indices
    top=m.topk(2,1).indices
    assert (seed==top[:,0]).all()
    other={}
    values=[]
    for i in range(0,len(p),512):
        sl=slice(i,i+512)
        a,b=p[sl],m[sl]
        hits=count[groups[sl],None]
        ref=t.where(hits>1,(means[groups[sl]]-a)/(hits-1).clamp_min(1),b)
        low=t.minimum(a,b)
        for tag,score in [('test',low-ref),('min',low),('own',a.clone()),('diff',a-ref)]:
            score.scatter_(1,seed[sl,None],-2.)
            best,ix=score.max(1)
            if tag=='test':values.append(best)
            other.setdefault(tag,[]).append(ix)
    codes={k:t.stack([seed,t.cat(z)],1) for k,z in other.items()}
    g=groups.cpu().numpy()
    perm=np.arange(len(p))
    rng=np.random.default_rng(42)
    for c in np.unique(g):
        idx=np.flatnonzero(g==c)
        perm[idx]=rng.permutation(idx)
    codes['sham']=t.stack([seed,codes['test'][perm,1]],1)
    codes.update(top=top,photo=own)
    for k,x in codes.items():
        z=x.cpu().numpy().astype('<u2')
        assert np.all(z[:,0]!=z[:,1])
        assert z.nbytes==4*len(p)
        assert np.array_equal(z,x.cpu().numpy())
        codes[k]=t.from_numpy(z.astype(np.int64)).cuda()
    packed=np.sort(codes['test'].cpu().numpy(),axis=1)
    return codes,dict(n=len(p),groups=len(first),largest=int(count.max()),nonpositive=int((t.cat(values)<=0).sum()),
            unique_pairs=len(np.unique(packed,axis=0)),bytes_per_photo=4,distinct=dict(
            top=float((top[:,1]!=codes['test'][:,1]).float().mean()),sham=float((codes['sham']!=codes['test']).any(1).float().mean())))


def order_score(primary,secondary):
    ids=secondary.argsort(1,descending=True)
    order=ids.gather(1,primary.gather(1,ids).argsort(dim=1,descending=True,stable=True))
    return t.empty_like(order).scatter_(1,order,-t.arange(len(order[0]),device=order.device)[None].expand_as(order))


def assess(scores,y,main='test'):
    a={k:t.cat(v).double().numpy() for k,v in scores.items()}
    return dict(metrics={k:v.mean(0).tolist() for k,v in a.items()},
       differences={k:interval(a[main][:,0]-v[:,0],y) for k,v in a.items() if k!=main})


@t.inference_mode()
def run(j):
    V,m,_,G,Q,B,T=load_words(j)
    p,M=local(G,T)
    codes,details=build(p,M)
    del p
    M.square_()
    M.div_(M.sum(1,keepdim=True))
    idx=codes['test']
    strength=M.amax(1).half().float()
    perm=[t.tensor(np.random.default_rng(seed).permutation(len(G)),device=G.device) for seed in (42,43)]
    P=post(B,T)
    _,_,gl,_,Y=paths('sketchy_'+j)
    gl=gl.cuda()
    o={}
    for i in range(0,len(Y),384):
        sl=slice(i,i+384)
        q=post(Q[sl],T)
        s={k:q[:,d[:,0]]+q[:,d[:,1]] for k,d in codes.items()}
        a=q[:,idx[:,0]]
        b=q[:,idx[:,1]]
        s.update(first=a,weighted=a*strength,ordered=order_score(a,b),
                 qg=q@M.T,p376=q@P.T,fp=V[sl,0].cuda()@m.G.T)
        y=Y[sl].cuda()
        for name,score in s.items():
            for n,pi in enumerate(perm if name in ('test','top','first','ordered') else perm[:1]):
                o.setdefault(name+('_43' if n else ''),[]).append(measure(score[:,pi],gl[pi],y,j).cpu())
    d=assess(o,Y.numpy())
    d.update(details,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated())
    print(j,details,{k:round(v[0],3) for k,v in d['metrics'].items()})
    assert abs(d['metrics']['qg'][0]-[84.0467,77.6547][int(j)-1])<.02
    save('two_word',j,d)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
