"""Independent K/V factorial for each domain against the fixed other endpoint."""
import json, torch,numpy as np
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import score

@torch.inference_mode()
def run():
    io.setup();ref=json.loads((io.OUT/'zero.json').read_bytes());bank=[];cache=[]
    for tag in ['sketch','photo']:
        f=io.META/f'kv-{tag}.pt';m=json.loads(f.with_suffix('.json').read_bytes())
        assert io.sha(f)==m['sha256'] and m['source']=='d8ee8be8f10bd4317942519b7bf79e42fe49749c0baa091f78aa6ab3621f7ad6'
        assert m['reference']==ref['tensors'][tag] and max(m['errors'].values())==0
        bank.append(torch.load(f,map_location='cuda',weights_only=True));cache.append(m['sha256'])
    _,gl,src=io.labels();lab=gl[src];results=[]
    for side in range(2):
        for state in ('00','10','01','11'):
            q,g=[b[state if k==side else '11'] for k,b in enumerate(bank)];rows=[]
            for lo in range(0,len(q),64):
                sl=slice(lo,lo+64);v=(q[sl]@g.T).cpu();y=lab[sl]
                m=score.evaluate.batched_metrics(v,y,gl,0,100)
                if lo%4096==0:
                    c=score.metrics.evaluate_batch(list(zip(v,y,strict=True)),gl,0,100)
                    torch.testing.assert_close(m,c,rtol=0,atol=1e-6)
                same=y[:,None]==gl[None];t=v.gather(1,src[sl,None]);p=same.sum(1)
                mu=((v*same).sum(1)-t[:,0])/(p-1);neg=(v*~same).sum(1)/(len(gl)-p)
                rows.append(torch.column_stack((m,mu-neg,(v>t).sum(1),t[:,0]-mu)))
            x=torch.cat(rows).numpy();results.append(x);print(side,state,x.mean(0,dtype=float),flush=True)
    np.savez_compressed(io.OUT/'readgate.npz',x=np.stack(results),cache=cache,code=io.sha(__file__),zero=ref['sha256'],gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
