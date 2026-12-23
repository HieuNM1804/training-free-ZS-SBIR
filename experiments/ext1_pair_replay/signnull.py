"""Conditional nuisance energy under independent coordinate signs, Ext-1 only."""
import numpy as np,torch
from .head_pairs import bracket,io,freeze

@torch.inference_mode()
def run():
    io.setup();_,gl,src=io.labels();lab=[gl[src].cuda(),gl.cuda()];h=np.ones((1,1))
    for _ in range(9):h=np.block([[h,h],[h,-h]])
    q,r=np.linalg.qr(np.random.default_rng(42).normal(size=(512,512)))
    rot=[torch.tensor(x,device='cuda') for x in [np.eye(512),h/np.sqrt(512),q*np.sign(r.diagonal())]]
    result=[];hashes=[]
    for side,role in enumerate(['sketch','photo']):
        v,old,op,log=freeze.cached(role);hashes.append(log['sha256'])
        P=freeze.source(['photo','sketch'][side])[0]['visual'].cuda().double();rows=[]
        Pg=[(P@u).square().T.contiguous() for u in rot];op={k:t.double() for k,t in op.items()}
        for start in range(0,len(v),32):
            sl=slice(start,start+32);w=old['attention'][sl].cuda().double()
            a=freeze.linear((v[sl].cuda().double()*w.unsqueeze(-1)).transpose(1,2).flatten(2),op)
            scale=(a@a.transpose(1,2)).flatten(1).norm(dim=1)[:,None]
            s=(a@P.T).square().sum(1)/scale
            i,j,l,r,m,gap=bracket(s,lab[side][sl,None]==lab[1-side]);ok=gap<=1e-3
            i,j,l,r,m,gap=[u[ok] for u in (i,j,l,r,m,gap)]
            D=torch.stack([((a@u).square().sum(1)@b/scale).log() for u,b in zip(rot,Pg)],2)
            out=s.new_zeros((len(s),2,7));delta=D[i,l]+(D[i,r]-D[i,l])*m[:,None]-D[i,j]
            vals=torch.cat([torch.ones_like(m[:,None]),delta,(delta.sign()+1)/2],1)
            out[:,0].index_add_(0,i,vals);out[:,1].index_add_(0,i,vals*(gap<=1e-4)[:,None])
            rows.append(out.cpu())
        x=torch.cat(rows).numpy();print(role,x.sum(0));result.append(x)
    np.savez_compressed(io.OUT/'signnull.npz',sketch=result[0],photo=result[1],code=io.sha(__file__),ref=io.sha(io.OUT/'head_pairs.npz'),cache=hashes,gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
