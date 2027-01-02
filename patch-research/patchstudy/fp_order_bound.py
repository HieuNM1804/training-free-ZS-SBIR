"""Exact post-hoc upper bound. No labels are supplied to the FP score function."""
from fp_cross_check import score,verify,balanced,Readouts,load,paths
from direct_core import init,save,t,np,labels,verified,interval
from direct_verify import replay
from ranking_depth import measure
import time,os,json,ctypes as C,subprocess as sp,itertools as it,hashlib
from pathlib import Path


def build():
    src=Path(__file__).with_name('fp_order_dp.cpp')
    so=Path.cwd()/'fp_order_dp.so'
    sp.run(['g++','-O3','-fPIC','-shared','-std=c++17','-fopenmp',str(src),'-o',str(so)],check=True)
    proc=C.CDLL(str(so)).interleave
    proc.argtypes=[C.c_int]*3+[C.c_void_p]*4+[C.c_int]
    proc.restype=C.c_int
    def solve(hit,bit,K,threads=10):
        m,n=hit.shape
        assert bit.shape==hit.shape and hit.dtype==bit.dtype==np.uint8
        assert hit.flags.c_contiguous and bit.flags.c_contiguous
        perm=np.empty((m,n),np.int16)
        opt=np.empty(m,np.float64)
        bad=proc(m,n,K,hit.ctypes.data,bit.ctypes.data,perm.ctypes.data,opt.ctypes.data,threads)
        assert bad==0,bad
        return perm,opt
    return solve,hashlib.sha256(src.read_bytes()).hexdigest()


def exhaustive(solve):
    # Every possible labeling, assignment to the streams and cutoff for n<=6.
    err=0.
    total=0
    for n in range(1,7):
        bs=np.array(list(it.product([0,1],repeat=n)),dtype=np.uint8)
        hit=np.ascontiguousarray(np.tile(bs,(len(bs),1)))
        bit=np.ascontiguousarray(np.repeat(bs,len(bs),axis=0))
        for K in range(1,n+1):
            ref=[]
            for b in bs:
                q=[np.flatnonzero(b==g) for g in (0,1)]
                # Enumerate legal interleavings, with no dynamic program.
                plans=[]
                for loc in it.combinations(range(n),len(q[1])):
                    mask=np.zeros(n,bool)
                    mask[list(loc)]=True
                    z=np.empty(n,int)
                    z[mask]=q[1]
                    z[~mask]=q[0]
                    plans.append(z[:K])
                v=bs[:,np.stack(plans)]
                h=v.sum(2)
                a=(v*v.cumsum(2)/np.arange(1,K+1)).sum(2)/np.maximum(1,h)
                ref.extend(a.max(1)*100)
            _,u=solve(hit,bit,K,2)
            err=max(err,abs(u-ref).max())
            total+=len(ref)
    assert err<1e-10
    return dict(trials=total,max_abs=float(err),n=6)


def freeze(j,model):
    src={'ce_tokens'+j+'.npy':'ce_tokens','fp_reflect'+j+'.npy':'fp_reflect_encode',
         'photo'+j+'.npy':'gallery_fp'}
    sha={k:verified((k,z)) for k,z in src.items()}
    x,y,h=[t.as_tensor(np.load(path,mmap_mode='c'),device='cuda') for path in src]
    H=h.T.contiguous()
    ck=verify(j,model,x,y,H)
    a,b=[H.new_empty(len(x),len(H)) for _ in range(2)]
    bit=t.empty_like(a,dtype=t.bool)
    for i in range(0,len(x),64):
        sl=slice(i,i+64)
        d,c=score(x[sl],y[sl],H)
        a[sl],b[sl],bit[sl]=d['fp'],d['both'],c==6
        # Equivalent check in terms of maxima excluding FP, recomputed from original columns.
        if not i:
            so=x[sl]@H.T
            ro=y[sl]@H.T
            sf=so[:,0]>=so[:,1:].amax(1)
            rf=ro[:,0]>=ro[:,1:].amax(1)
            assert t.equal(bit[sl],sf&rf)
    ck['bit_hash']=hashlib.sha256(bit.cpu().numpy()).hexdigest()
    ck['both_hash']=hashlib.sha256(b.cpu().numpy()).hexdigest()
    old='fp_cross_check_'+j+'.json'
    sha[old]=verified((old,'fp_cross_check'))
    prev=json.loads(Path(old).read_bytes())
    assert ck['both_hash']==prev['check']['hash']['both']
    print(j,'frozen',ck['both_hash'],ck['bit_hash'],flush=True)
    return a,b,bit,sha,ck,prev


def local_comparison(base,h,b,y):
    # Equal weight to correct-above and incorrect-above. Only evaluation sees relevance.
    rows={}
    for k,n in [('full',base.size(1)),('top',200)]:
        allrows=[]
        for start in range(0,len(h),192):
            sl=slice(start,start+192)
            x=base[sl,:n]
            hit=h[sl,:n]
            flag=b[sl,:n]
            diff=hit[:,:-1]!=hit[:,1:]
            front=hit[:,:-1]
            gap=(x[:,:-1]-x[:,1:]).double()
            single=flag[:,:-1]^flag[:,1:]
            correct=t.where(front,flag[:,:-1],flag[:,1:])
            acc=50.+50.*((correct.double()*2-1)*single.double())
            g1=[]
            for direction in (front,~front):
                w=diff&direction
                a=[w.sum(1),(acc*w).sum(1),(single&w).sum(1)*100,(gap*w).sum(1)]
                z=w&single
                a.extend([z.sum(1),(acc*z).sum(1),(gap*z).sum(1)])
                g1.append(t.stack(a,1))
            allrows.append(t.stack(g1,1).cpu().numpy())
        m=np.concatenate(allrows)
        rows[k+'_all']=balanced(m[:,:,:4],y,['acc','different','gap'])
        rows[k+'_diff']=balanced(m[:,:,4:],y,['acc','gap'])
    return rows


@t.inference_mode()
def run(j,model,solve,test,source):
    start=time.monotonic()
    a,b,bit,sha,ck,prev=freeze(j,model)
    sha['fp_order_dp.cpp']=source
    names,L,Y,pi=labels(j)
    y=Y.cpu().numpy()
    col=int(j)-1
    K=len(L) if not col else 200
    rows,ranks={},{}
    def evaluate(k,m):
        parts=[measure(s[:,pi],L,z,True) for s,z in zip(m.split(384),Y.split(384))]
        rows[k],ranks[k]=[t.cat(v) for v in zip(*parts)]
    evaluate('fp',a)
    evaluate('both',b)
    del a
    s=b[:,pi]
    order=s.argsort(dim=1,descending=True,stable=True)
    h=L[order]==Y[:,None]
    f=bit[:,pi].gather(1,order)
    hits=h.byte().cpu().numpy()
    flag=f.byte().cpu().numpy()
    hit_rate=((f&h).sum(1)/h.sum(1)*100).double().mean()
    miss_rate=((f&~h).sum(1)/(~h).sum(1)*100).double().mean()
    ck['rates']=[float(hit_rate),float(miss_rate)]
    assert all(abs(v-prev['drops']['marginal'][k][0])<1.e-4 for k,v in zip(('hit_fp_twice','miss_fp_twice'),ck['rates']))
    comparisons=local_comparison(s.gather(1,order),h,f,y)
    print(j,'matches',[(k,z['values']['acc'][0]) for k,z in comparisons.items()],flush=True)
    del s,h,f,b,bit
    rng=np.random.default_rng(42)
    for k in ('real','sham'):
        flags=flag if k=='real' else rng.permuted(flag,axis=1)
        assert np.array_equal(flag.sum(1),flags.sum(1))
        perm,opt=solve(hits,flags,K)
        print(j,k,'optimal',opt.mean(),round(time.monotonic()-start,1),flush=True)
        parts=[]
        for i in range(0,len(Y),384):
            z=slice(i,i+384)
            idx=t.as_tensor(perm[z],device=Y.device,dtype=t.long)
            o=order[z].gather(1,idx)
            # Strict unique surrogate scores for the evaluator, no rounding ties.
            source_rank=t.arange(len(L),0,-1,device=Y.device,dtype=t.float32)
            v=t.empty_like(o,dtype=t.float32).scatter_(1,o,source_rank.expand_as(o))
            parts.append(measure(v,L,Y[z],True))
        rows[k],ranks[k]=[t.cat(r) for r in zip(*parts)]
        ck[k]=float(np.abs(rows[k][:,col].numpy()-opt).max())
        assert ck[k]<1.e-7 and np.min(opt-rows['both'][:,col].numpy())>-1e-8
        del perm
    data={k:r[:,[col,col+2,4,5,11]].numpy() for k,r in rows.items()}
    means={k:m.mean(0).tolist() for k,m in data.items()}
    delta={k:[interval(v,y) for v in (data['real']-u).T] for k,u in data.items() if k!='real'}
    control=interval(data['sham'][:,0]-data['both'][:,0],y)
    classes={n:{k:float(v[y==i,0].mean()) for k,v in data.items()} for i,n in enumerate(names)}
    n_ties=int((abs(data['real'][:,0]-data['both'][:,0])<1.e-8).sum())
    print(j,'bound over FP',delta['fp'][0], 'over sham',delta['sham'][0],flush=True)
    kd=replay(j,rows,ranks,L,Y)
    save('fp_order_bound',j,dict(metrics=means,oracle_only=['real','sham'],delta=delta,sham_over_both=control,
         tied=n_ties,classes=classes,check=ck,inputs=sha,proof=test,comparisons=comparisons,kd=kd,
         seconds=time.monotonic()-start,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    solver,digest=build()
    check=exhaustive(solver)
    print('exhaustive',check,flush=True)
    model=Readouts(load())
    for j in '12':run(j,model,solver,check,digest)
    print('DONE')
