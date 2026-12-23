from . import vote
from .pooling import neighbors,prepare
from experiments.ext1_pair_replay.radial import io,metric
from experiments.ext1_pair_replay.role_energyclamp import assess
import sys, numpy as np, torch as t
@t.inference_mode()
def run(dev):
    io.setup();t.set_num_threads(2);t.manual_seed(42)
    m=io.META/'native18.pt';f=t.load(m,map_location='cpu',mmap=True,weights_only=True)
    q,g,T=[f[k].cuda() for k in ('q','g','N')];idx=neighbors(g,256);W=vote.matrix(idx)
    Q,G=prepare(q,g,T,'Z');z=t.cat([b@G.T for b in Q.split(64)])
    del Q,G
    modes=('reverse','correct') if dev==0 else ('forward','l2')
    rows=[];errs=[];tags=[]
    for mode in modes:
        A=vote.orient(W,mode)
        score=z if mode!='l2' else -t.sqrt((2-2*(q@g.T)).clamp_min(0))
        print(mode,flush=True)
        for step,x in zip((1,10),vote.votes(score,A)):
            # A column sums to at most the total votes of k seeds, or ~k after correction.
            x.div_(.5*step+(2 if mode=='l2' else 1.00001))
            assert x.max()<=1 and x.min()>=-1
            val,e=assess((i,x[i:i+64].cpu()) for i in range(0,len(x),64));rows.append(val);errs.append(e);tags.append(mode+str(step))
        del A,x
    np.savez_compressed(io.OUT/f'goal23_vote{dev}.npz',result=rows,err=errs,mode=tags,seed=42,code=io.sha(__file__),pool=io.sha(vote.__file__),cache=io.sha(m),metric=io.sha(metric.metrics.__file__),dev=dev,gpu=t.cuda.get_device_name())
if __name__=='__main__':run(int(sys.argv[1]))
