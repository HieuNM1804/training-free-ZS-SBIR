"""The differential and a finite invariant set of B1, computed without autograd."""

import torch
from torch.nn import functional as F


def orthonormal_rows(rows):
    gram=rows@rows.transpose(1,2)
    values,axes=torch.linalg.eigh(gram.cpu())
    inv=torch.where(values>512*torch.finfo(values.dtype).eps*values[:,-1:],values.clamp_min(1e-30).rsqrt(),0)
    return (inv[:,:,None]*axes.transpose(1,2)).to(rows.device)@rows


def component(v,basis):
    return ((basis*v[:,None,:]).sum(2)[:,None,:]@basis).squeeze(1)


def equal_angle(v,unit,guide):
    cos=(v*unit).sum(1,keepdim=True).clamp(-1,1)
    other=guide.roll(137,1)
    tangent=F.normalize(other-(other*v).sum(1,keepdim=True)*v,dim=1)
    return cos*v+(1-cos.square()).clamp_min(0).sqrt()*tangent


class Bottleneck:
    def __init__(self,model,patch):
        self.m=model
        eye=torch.eye(512,dtype=torch.float64,device=model.domain.device)
        self.linear=(eye-model.domain@model.domain.T)@(eye-model.common@model.common.T)@(model.input_basis*model.input_scale)
        self.inverse=torch.linalg.pinv(self.linear.cpu(),rtol=1e-10).to(self.linear)
        self.lost=eye-self.linear@self.inverse
        x=patch.double().cpu()
        mu=x.mean(0)
        centered=x-mu
        values,basis=torch.linalg.eigh(centered.T@centered/len(x))
        self.white=((basis*(values.clamp_min(0)+values.mean()).rsqrt())@basis.T).to(self.linear)
        self.mu=mu.to(self.linear)

    def code(self,u):
        return F.normalize(u.double()@self.linear,dim=1)

    def state(self,z,k,beta):
        val,ids=(z@self.m.atoms.T).topk(k,dim=1)
        p=(beta*val).softmax(1)
        t=F.normalize(self.m.to_output((p[:,:,None]*self.m.target[ids]).sum(1)),dim=1)
        return t,ids

    def read(self,u,patch,k,beta,diagnose=False):
        u=u.double()
        z=self.code(u)
        t,ids=self.state(z,k,beta)
        words=self.m.atoms[ids]
        v=F.normalize((patch.double()-self.mu)@self.white,dim=1)
        # Differential of a normalized linear image code, followed by relative
        # logits. Common additive shifts of selected logits have no effect on B1.
        contrasts=words[:,:-1]-words[:,-1:]
        tangent=contrasts-(contrasts*z[:,None,:]).sum(2)[:,:,None]*z[:,None,:]
        normals=tangent@self.linear.T
        basis=orthonormal_rows(normals)
        seen=component(v,basis)
        blind=F.normalize(v-seen,dim=1)
        wrong=equal_angle(v,blind,seen)
        assert (normals@blind.unsqueeze(2)).abs().max()<1e-7
        assert ((blind*v).sum(1)-(wrong*v).sum(1)).abs().max()<1e-7
        word_basis=orthonormal_rows(words)
        fixed=component(z,word_basis)
        rem=z-fixed
        r=F.normalize(rem,dim=1)
        false_r=equal_angle(z,r,fixed)
        out={"text":t.float(),"white":v.float(),"blind":blind.float(),"wrong":wrong.float(),
             "seen":F.normalize(seen,dim=1).float(),"code":z.float(),"fiber":r.float(),"fiber_wrong":false_r.float(),
             "blind_mass":(1-seen.square().sum(1)).float()}
        if diagnose:
            eps=.001
            for key,direction in (("blind",blind),("same_angle",wrong),("readable",F.normalize(seen,dim=1))):
                plus=self.code(u+eps*direction)
                minus=self.code(u-eps*direction)
                diff=((plus-minus)[:,None,:]*contrasts).sum(2)/(2*eps)
                out["derivative_"+key]=diff.square().sum(1).sqrt().float()
            # Stay inside the attainable linear image of B1's preprocessing map.
            # The input is a feature-space intervention, with an explicit native preimage.
            s=self.code(u.roll(137,1))
            s=s-component(s,word_basis)
            s=F.normalize(s-(s*r).sum(1,keepdim=True)*r,dim=1)
            for degrees in (1,10):
                angle=torch.tensor(degrees*3.141592653589793/180,dtype=z.dtype,device=z.device)
                zz=fixed+angle.cos()*rem+angle.sin()*rem.norm(dim=1,keepdim=True)*s
                assert (zz.norm(dim=1)-1).abs().max()<1e-8
                assert ((zz-z)[:,None,:]*words).sum(2).abs().max()<1e-8
                perturbed=F.normalize((u@self.linear).norm(dim=1,keepdim=True)*(zz@self.inverse)+u@self.lost,dim=1)
                replay=self.code(perturbed)
                assert (zz-replay).abs().max()<1e-7
                newtext,newids=self.state(replay,k,beta)
                same=(ids.sort(1).values==newids.sort(1).values).all(1)
                err=(newtext-t).abs().amax(1)
                assert not same.any() or err[same].max()<1e-7
                out[f"same_support_{degrees}"]=same
                out[f"same_error_{degrees}"]=torch.where(same,err,0.).float()
                out[f"native_angle_{degrees}"]=torch.rad2deg(torch.acos(
                    (F.normalize(u,dim=1)*perturbed).sum(1).clamp(-1,1))).float()
        return out


def scores(q,g):
    dot=lambda a,b:q[a]@g[b].T
    text=q["text"]@g["native"].T
    pairs={"white":("white","white"),"blind_query":("blind","white"),"blind_both":("blind","blind"),
           "wrong_query":("wrong","white"),"readable_query":("seen","white"),"code":("code","code"),
           "fiber_query":("fiber","code"),"fiber_both":("fiber","fiber"),"fiber_wrong":("fiber_wrong","code")}
    out={"baseline1":text}
    for name,(left,right) in pairs.items():
        v=dot(left,right)
        out[name+"/b1"]=.75*text+.25*v
        out[name+"/image"]=v
    return out
