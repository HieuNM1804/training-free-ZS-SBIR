"""Check class transfer, diagnostics only. No model reruns or input edits."""
import numpy as np,torch
from torch.nn.functional import normalize
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze, score

@torch.inference_mode()
def run():
    io.setup();V,Q,op,log=freeze.cached('sketch');G=freeze.source('photo')[0]['visual'].cuda()
    _,gl,src=io.labels();lab=gl[src];L=gl.cuda();rows=[];err=0.
    idx=src.cuda();y=lab.cuda();sources=idx.unique();tags=L[sources];gallery=G.double();P=gallery[sources]
    half=torch.as_tensor(np.load(io.OUT/'halves.npz')['half'],device='cuda')[sources]
    ap=torch.as_tensor(np.load(io.OUT/'omit.npz')['x'][:,:,:3],device='cuda')
    rng=np.random.default_rng(42);Y=Q['visual'].double();r=src.numpy();m=[np.flatnonzero(r==k) for k in sources.cpu().numpy()]
    files=[io.META/f'kv-{k}.pt' for k in ('sketch','photo')]
    assert list(np.load(io.OUT/'readgate.npz')['cache'])==[io.sha(f) for f in files]
    a,b=[torch.load(f,map_location='cpu',weights_only=True) for f in files];parts=[]
    for key in ('00','10','01','11'):
        Z=a[key].double();parts.extend([b[key][sources.cpu()].double(),torch.stack([Z[g].mean(0) for g in m])])
    T=torch.cat(parts,1).cuda();assert T.shape==(2500,4096)
    for i in range(0,len(V),32):
        sl=slice(i,i+32);a=Q['attention'][sl].cuda().double();v=V[sl].cuda().double()
        a=a/a.sum(-1,keepdim=True);assert a.max()<1
        x=(a.unsqueeze(-1)*v).sum(2,keepdim=True)
        z=x+(x-v)*(a/(1-a)).unsqueeze(-1)
        if i==0:
            for k in [0,24,48]:
                b=a.clone();b[:,:,k]=0;b/=b.sum(2,keepdim=True)
                torch.testing.assert_close(z[:,:,k],(b.unsqueeze(-1)*v).sum(2),rtol=1e-8,atol=1e-9)
        w=torch.cat([x,z],2).transpose(1,2).flatten(2)
        t=normalize(freeze.linear(w.float(),op),dim=2);q=Q['visual'][sl].cuda()
        err=max(err,(t[:,0]-q).abs().max().item());t[:,0]=q
        stats=[]
        for keep,col in [(half>=0,0),(half==0,2),(half==1,1)]:
            pos=(y[sl,None]==tags)&(idx[sl,None]!=sources)&keep;neg=(y[sl,None]!=tags)&keep
            def center(b):
                assert b.any(1).all()
                return ((b.double()@T)/b.sum(1,keepdim=True)).view(len(b),8,512)
            targets=(center(pos)-center(neg)).transpose(1,2)
            choice=(t.double()@targets).argmax(1)
            stats.append(ap[sl,:,col].gather(1,choice))
        rows.append(torch.stack(stats,1).cpu())
    assert err<1e-5
    z=torch.cat(rows).numpy();print(z.mean(0,dtype=float))
    np.savez_compressed(io.OUT/'gap_site.npz',x=z,code=io.sha(__file__),ref=io.sha(io.OUT/'paired_choice.npz'),cache=log['sha256'],err=err,gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
