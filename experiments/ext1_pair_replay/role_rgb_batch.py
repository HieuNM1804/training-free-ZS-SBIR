"""Audit batch arithmetic with fixed visual and text features."""
from .radial import io,torch,np,metric
from . import native_ties as nt,refine_descriptor as rd

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached()
    read=rd.ReferenceMeasure(c['W'].cuda(),c['N'].cuda())
    path=io.OUT/'role_rgb_api.npz';api=np.load(path)['x'][1]
    ref=np.load(io.META/'role_anova_ref.npz')['ap'][0]
    rows=[]
    for size in (64,512):
        def encode(key,role):
            return torch.cat([read.descriptor(x.cuda(),role) for x in c[key].split(size)])
        Q=encode('q','sketch');G=encode('g','photo')
        g=torch.tensor(r['g']);y=g[torch.tensor(r['s'])];out=[]
        for i in range(0,len(Q),64):
            a=slice(i,i+64);out.append(metric.evaluate.batched_metrics((Q[a]@G.T).cpu(),y[a],g,0,100))
        x=torch.cat(out).double().numpy()
        rows.append([np.sum(x[:,0]!=ref),np.sum(x[:,0]!=api[:,0]),np.sum(x[:,1]!=api[:,1]),np.max(abs(x[:,0]-ref)),np.max(abs(x[:,0]-api[:,0]))])
        print(size,rows[-1],flush=True);del Q,G
    np.savez_compressed(io.OUT/'role_rgb_batch.npz',rows=rows,code=io.sha(__file__),rgb=io.sha(path),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
