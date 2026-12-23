"""Compare AP costs and source pair tests for three frozen Ext-1 descriptors."""
import numpy as np, torch
from torch.nn.functional import normalize
from .head_pairs import io,freeze
from . import ref_bilinear as bl

@torch.inference_mode()
def run():
    io.setup();q,f,log=bl.messages('sketch');g=freeze.source('photo')[0]['visual'].cuda()
    _,gl,src=io.labels();y=gl[src];p=normalize(bl.signed_root(g));rows=[];bank=[]
    for i in range(0,len(f),64):
        sl=slice(i,i+64);t=q[sl];F=f[sl]
        A=normalize(bl.signed_root(t.transpose(1,2)@t).flatten(1)).view(-1,512,512)
        full=torch.cat([((A@z.T)*z.T).sum(1) for z in p.split(1024)],1)
        scores=torch.stack([F@g.T,(normalize(bl.signed_root(F))@p.T).square(),full]).cpu()
        bank.append(scores[:,:,src]);parts=[]
        for v in scores:
            s=((v+1)*.5).clamp(min=torch.finfo(v.dtype).eps,max=1.)
            order=s.topk(len(gl),dim=1).indices;lab=gl[order];hit=(lab==y[sl,None]).double()
            w=hit/(hit.sum(1,True)*torch.arange(1,len(gl)+1));cost=(1-hit)*w.flip(1).cumsum(1).flip(1)
            parts.append(w.new_zeros(len(v),25).scatter_add_(1,lab,cost))
        rows.append(torch.stack(parts));
        if i%2048==0:print(i,flush=True)
    x=torch.cat(rows,1).numpy();Z=torch.cat(bank,1).double();del bank
    rd=np.random.default_rng(42);j=np.empty((len(y),1024),int)
    for k in range(25):j[y==k]=rd.choice(np.where(y.numpy()!=k)[0],size=(int((y==k).sum()),1024))
    def win(m):return (m>0).double()+.5*(m==0)
    out=[]
    for k in range(3):
        s=Z[k];i=np.arange(len(y))[:,None];d=s.diag();a=d[i]-s[i,j];b=d[j]-s[j,i]
        out.append(torch.stack([.5*(win(a)+win(b)).mean(1),win(a+b).mean(1)]).numpy())
    print(1-x.sum(2).mean(1),np.array(out).mean(2),flush=True)
    np.savez_compressed(io.OUT/'gram_common.npz',x=x,pair=out,code=io.sha(__file__),ref=io.sha(io.OUT/'basis.npz'),bl=io.sha(bl.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
