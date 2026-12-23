"""Photo normalization factorial with the original official evaluator."""
from pathlib import Path
import os
from .role_b1inverse import source,io,t,np,nt,pv,metric,normalize


@t.inference_mode()
def run():
    io.setup();t.set_num_threads(2);r,c=nt.cached();tag=Path(__file__).stem
    k='W' if tag=='role_bcycleeval' else 'N';file=io.OUT/(tag[:-4]+'word.npz')
    w=t.from_numpy(np.load(file)['w']).cuda().float();T=c[k].cuda()
    Q,G=[t.cat([(100*(b.cuda()@h.T)).softmax(1) for b in c[a].split(512)]) for a,h in zip('qg',T)]
    u=Q*w;u=u/u.sum(1,True);v=G*w;z=v.sum(1,True);assert z.min()>0
    g=t.from_numpy(r['g']);y=g[r['s']];out=[]
    for j,(q,h) in enumerate([(Q,G),(u,v),(Q,G/z),(u,v/z)]):
        rows=[]
        for i in range(0,len(y),64):
            sl=slice(i,i+64);s=(q[sl]@h.T).cpu()
            rows.append(t.cat([metric.evaluate.batched_metrics(s,y[sl],g,a,b) for a,b in [(0,100),(200,200)]],1))
        x=t.cat(rows);print(k,j,x.double().mean(0),flush=True);out.append(x)
    np.savez_compressed(io.OUT/(tag+'.npz'),values=t.stack(out,1).numpy(),z=z.flatten().cpu().numpy(),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),word=io.sha(file),ev=io.sha(metric.evaluate.__file__),dev=os.environ['CUDA_VISIBLE_DEVICES'],ck=io.visual.CHECKPOINT_SHA)
if __name__=='__main__':run()
