"""Source-excluded prototype diagnostic after single-image feature extraction."""
import torch,numpy as np
from torch.nn.functional import normalize,one_hot
from .head_pairs import io,freeze

@torch.inference_mode()
def run():
    from experiments.ext1_visual_error_audit.mvp import score
    from scipy.optimize import nnls,linprog
    io.setup();v,old,op,log=freeze.cached('sketch');rows=[];err=0.;proofs=[]
    g=freeze.source('photo')[0]['visual'].cuda().double();_,gl,src=io.labels();gl=gl.cuda();src=src.cuda()
    proto=torch.stack([g[gl==i].mean(0) for i in range(25)]);counts=gl.bincount()
    for l in range(0,len(v),64):
        sl=slice(l,l+64);t=v[sl].cuda();a=old['attention'][sl].cuda();edge=old['edge'][sl].cuda()>0
        def read(x):return freeze.linear(x.transpose(1,2).reshape(len(t),49,768),op).double()
        m=read(t*a[:,:,:,None]);m=m/m.sum(1).norm(dim=-1)[:,None,None];q=m.sum(1)
        err=max(err,float((q-old['visual'][sl].cuda()).abs().max()))
        f=normalize(m,dim=2);u=normalize(read(t),dim=2)
        ix=src[sl];y=gl[ix];r=torch.arange(len(t),device='cuda');p=proto.repeat(len(y),1,1)
        p[r,y]=(proto[y]*counts[y,None]-g[ix])/(counts[y,None]-1)
        cls=(f@p.transpose(1,2)).argmax(2);win=cls==y[:,None]
        yes=win&edge;n=yes.sum(1)
        order=a.mean(1).masked_fill(~edge,-1).argsort(dim=1,descending=True,stable=True)
        rays=normalize(m.gather(1,order[:,:,None].expand_as(m)).cumsum(1),dim=-1)
        target=normalize((m*yes[:,:,None]).sum(1),dim=1)
        mat=p[r,y,None]-p
        B=(rays@mat.mT).cpu().numpy();margin=(mat@target[:,:,None]).squeeze(-1)
        L=edge.sum(1).tolist();Y=y.tolist();N=n.tolist();out=q.cpu().numpy();stats=[]
        for z,(P,h) in enumerate(zip(rays.cpu().numpy(),target.cpu().numpy())):
            if not N[z]:stats.append(np.zeros(9));continue
            J=np.arange(25)!=Y[z];P=P[:L[z]];A=B[z,:L[z]][:,J]
            co,_=nnls(P.T.copy(),h,maxiter=500);pr=co@P;norm=np.linalg.norm(pr)
            res=h-pr;kkt=max((P@res).max(),abs(res@pr),-co.min())
            direction=pr/norm if norm>1e-12 else P[(P@h).argmax()];out[z]=direction
            # minimize the largest expected margin over mixtures of rival classes
            sol=linprog(np.r_[np.zeros(24),1.],np.c_[A,-np.ones(len(P))],np.zeros(len(P)),np.ones((1,25))*np.r_[np.ones(24),0.],[1.],bounds=[(0,None)]*24+[(None,None)],method='highs')
            assert sol.success
            def simple(x):
                x=x.clip(0);return x/x.sum()
            ub=(A@simple(sol.x[:-1])).max();lb=(simple(-sol.ineqlin.marginals)@A).min()
            assert kkt<1e-7 and -1e-9<ub-lb<1e-5
            if ub < -1e-8 and N[z]>=2 and (A.max(0).min()>=-1e-8):
                proofs.append(np.r_[l+z,len(P),simple(sol.x[:-1]),np.pad(A@simple(sol.x[:-1]),(0,49-len(P)))])
            stats.append([N[z],direction@h,P[N[z]-1]@h,kkt,ub,lb,A.max(0).min(),float(margin[z].cpu().numpy()[J].min()),norm])
        ap=score.evaluate.batched_metrics((torch.from_numpy(out).cuda().float()@g.float().T).cpu(),y.cpu(),gl.cpu(),0,100)[:,0]
        rows.append(np.c_[stats,ap.numpy()]);
        if l%2048==0:print(l,err,flush=True)
    x=np.concatenate(rows);print(x.shape,x.min(0),x.max(0),flush=True)
    np.savez_compressed(io.OUT/'ordered_cone.npz',x=x,proofs=np.asarray(proofs).reshape(-1,75),err=err,code=io.sha(__file__),cache=log['sha256'],gpu=torch.cuda.get_device_name(),evaluator=io.sha(score.evaluate.__file__))
if __name__=='__main__':run()
