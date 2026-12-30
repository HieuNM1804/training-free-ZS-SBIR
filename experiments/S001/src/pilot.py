"""S001. Collect 33 independent versions per sketch. No labels in counter.scores."""
from gallery import *
from counter import scores,batches,NAMES
@t.inference_mode()
def pilot(split):
    v=load();names,g,y,q,x=paths(split);rng=np.random.default_rng(42)
    ix=np.sort(np.concatenate([rng.choice(np.flatnonzero(x.numpy()==c),12,replace=False) for c in range(len(names))]))
    bank=t.tensor(np.load('p_fp.npy'),device='cuda');assert bank.shape==(len(g),512)
    ref=t.tensor(np.load('q_fp.npy')[ix],device='cuda')@bank.T
    log('begin',split,len(ix),len(g));start=time.monotonic();a=[];h=[]
    for raw,checks in batches(Images([q[i] for i in ix]),workers=3,n=4):
        a.append(scores(v,raw,bank));h.append(checks)
        if len(a)%10==0:log('sketches',4*len(a))
    seconds=time.monotonic()-start; z=t.cat(a);err=(z[:,0]-ref.cpu()).abs().max().item();assert err<1e-4,err
    np.save('pilot.tmp.npy',z.numpy()); np.savez('pilot-meta.npz',indices=ix,audit=np.vstack(h),keys=NAMES,seconds=seconds,peak=t.cuda.max_memory_allocated(),fp_error=err)
    Path('pilot.tmp.npy').rename('pilot.npy');log('done',z.shape,seconds,err)
if __name__=='__main__':pilot(sys.argv[1])
