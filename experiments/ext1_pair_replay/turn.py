"""Minimal plane rotation of the sketch second moment. Frozen Ext-1 pilot."""
import sys,time,torch
from torch.nn.functional import normalize
from . import ref_bilinear as bl
from experiments.ext1_visual_error_audit.mvp import freeze,score
from experiments.ext1_visual_error_audit import capture as io


def transport(M,global_vector,check=False):
    A=normalize(bl.signed_root(M.transpose(1,2)@M).flatten(1)).reshape(-1,512,512).double()
    g=normalize(bl.signed_root(global_vector).double())
    val,U=torch.linalg.eigh(A)
    e=U[:,:,-1]; dot=(e*g).sum(1,True)
    e=e*torch.where(dot<0,-1.,1.)
    skew=g[:,:,None]*e[:,None,:]-e[:,:,None]*g[:,None,:]
    eye=torch.eye(512,dtype=A.dtype,device=A.device)
    Q=eye+skew+(skew@skew)/(1+dot.abs())[:,:,None]
    Y=Q@A@Q.transpose(1,2)
    res=((Y@g[:,:,None]).squeeze(2)-val[:,[-1]]*g).norm(dim=1)
    if check:
        assert (Q.transpose(1,2)@Q-eye).abs().max()<1e-10
        assert ((Q@e[:,:,None]).squeeze(2)-g).abs().max()<1e-10
        assert (Y.flatten(1).norm(dim=1)-A.flatten(1).norm(dim=1)).abs().max()<1e-10
    return Y.float(),torch.stack([dot.abs().flatten(),val[:,-1],res],1)

@torch.inference_mode()
def run(commit):
    io.setup();m,f,meta=bl.messages('sketch')
    p=normalize(bl.signed_root(freeze.source('photo')[0]['visual'].cuda()))
    start=time.monotonic();diag=[]
    def scorer(sl):
        Y,d=transport(m[sl],f[sl],True)
        if sl.start==0:
            alone,_=transport(m[:1],f[:1],True)
            torch.testing.assert_close(alone,Y[:1],rtol=0,atol=1e-6)
        assert d[:,2].max()<1e-9
        diag.append(d.cpu())
        return torch.cat([((Y@r.T)*r.T).sum(1) for r in p.split(1024)],1)
    diagnostics={}
    def evaluate(sl):
        s=scorer(sl)
        if sl.stop==len(m):diagnostics['diag']=torch.cat(diag).numpy()
        return s
    score.run('turn',commit,[__file__,bl.__file__],evaluate,diagnostics,
              [dict(branch='research/sketch-principal-transport',cache=meta['sha256'])])
    print('seconds',time.monotonic()-start)
if __name__=='__main__':run(sys.argv[1])
