"""Run from the restored Ext-1 environment. No labels are supplied to prepare()."""
from pathlib import Path
import importlib, numpy as np, torch as t, time, sys, os
from experiments.ext1_pair_replay import role_energyclamp as ev, role_zsingle as zs
from experiments.ext1_pair_replay.radial import io,metric
@t.inference_mode()
def run(key):
    method=importlib.import_module('experiments.paired_prompt.'+key)
    io.setup();t.set_num_threads(2);t.manual_seed(42)
    cache=io.META/'native18.pt';archive=t.load(cache,map_location='cpu',weights_only=True,mmap=True)
    assert archive['ck']==io.visual.CHECKPOINT_SHA and io.sha(zs.IDS)==zs.SHA
    q,g,T=[archive[x].cuda() for x in ('q','g','N')]
    ref=np.load(io.OUT/'native_support.npz');assert ref['cache']==io.sha(cache) and ref['ids']==zs.SHA
    assert (len(q),len(g))==(14179,17100) and T.shape==(2,32875,512)
    results=[];times=[];errors=[]
    for mode in method.MODES:
        print('BEGIN',key,mode,flush=True);start=time.monotonic()
        Q,G=method.prepare(q,g,T,mode)
        for x in [Q,G]:
            assert x.ndim==2 and x.isfinite().all()
        val,err=ev.assess((i,(Q[i:i+64]@G.T).cpu()) for i in range(0,len(q),64))
        if mode=='Z':np.testing.assert_allclose(val[:,:2],ref['N'][:,:2],atol=1.e-6,rtol=0.)
        results.append(val);errors.append(err);times.append(time.monotonic()-start)
        print('elapsed',times[-1],flush=True);del Q,G
    np.savez_compressed(io.OUT/('goal23_'+key+'.npz'),mode=method.MODES,result=results,errors=errors,times=times,seed=42,ref=io.sha(io.OUT/'native_support.npz'),cache=io.sha(cache),ck=archive['ck'],code=io.sha(method.__file__),runner=io.sha(__file__),ev=io.sha(metric.evaluate.__file__),metric=io.sha(metric.metrics.__file__),helper=io.sha(ev.__file__),gpu=t.cuda.get_device_name(),dev=os.environ['CUDA_VISIBLE_DEVICES'],peak=t.cuda.max_memory_allocated())
if __name__=='__main__':run(sys.argv[1])
