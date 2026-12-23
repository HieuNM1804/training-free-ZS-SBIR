import sys,numpy as np,torch as t
from .pair import pool,prepare,neighbors,update
from . import pair
from experiments.ext1_pair_replay.radial import io,metric
from experiments.ext1_pair_replay.role_energyclamp import assess
@t.inference_mode()
def run(dev):
 io.setup();t.set_num_threads(2);t.manual_seed(42)
 m=io.META/'native18.pt';f=t.load(m,map_location='cpu',mmap=True,weights_only=True)
 q,g,T=[f[k].cuda() for k in ('q','g','N')];idx=neighbors(g);Q,G=prepare(q,g,T,'Z');s=t.cat([b@G.T for b in Q.split(64)])
 del Q,G
 modes=[('mean',1),('pair',1),('maxout',1)] if dev==0 else [('random',1),('pair',2),('mean',2)]
 rows=[];err=[]
 for rule,n in modes:
  print(rule,n,flush=True)
  val,e=assess((i,update(s[i:i+64].double(),idx,rule,n).float().cpu()) for i in range(0,len(q),64));rows.append(val);err.append(e)
 np.savez_compressed(io.OUT/f'goal23_pair{dev}.npz',result=rows,err=err,mode=modes,seed=42,code=io.sha(__file__),pool=io.sha(pair.__file__),cache=io.sha(m),metric=io.sha(metric.metrics.__file__),dev=dev,gpu=t.cuda.get_device_name())
if __name__=='__main__':run(int(sys.argv[1]))
