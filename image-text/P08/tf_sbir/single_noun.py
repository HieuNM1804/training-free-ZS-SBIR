"""Share one latent noun between name agreement and B1's text-to-photo geometry."""

import torch
from torch.nn import functional as F

from tf_sbir.text_visual_fusion import TextQuery,check_file


def geometry(x):
    x=x.double().cpu()
    mu=x.mean(0,keepdim=True)
    z=x-mu
    e,u=torch.linalg.eigh(z.T@z/len(x))
    scale=(e.clamp_min(0)+e.mean()).sqrt()
    return mu.float().cuda(),((u/scale)@u.T).float().cuda(),((u*scale)@u.T).float().cuda()


class NounMatch:
    def __init__(self,assets,ref):
        self.b1=TextQuery(assets/"constants.pt")
        file=assets/"raw-text-bank.pt"
        check_file(file,"c7ef4b484b47cac539b3127a4f19c7eda3ea48efd7892f4e7e761d43950a0b1e")
        bank=torch.load(file,weights_only=True,map_location="cuda")
        self.draw=F.normalize(bank["source"].float(),dim=1)
        self.photo=F.normalize(bank["target"].float(),dim=1)
        self.pmu,self.pwhite,_=geometry(ref["patch"])
        _,self.white,self.dual=geometry(ref["native"])
        self.atoms=self.b1.output_atoms.float()
        self.dual_atoms=self.atoms@self.dual

    def prior(self,u,k,beta):
        m=self.b1
        x=F.normalize(u.double(),dim=1)
        x=F.normalize(x-(x@m.domain)@m.domain.T,dim=1)
        x=F.normalize(x-(x@m.common)@m.common.T,dim=1)
        x=F.normalize((x@m.input_basis)*m.input_scale,dim=1)
        val,idx=(x@m.atoms.T).topk(k,dim=1)
        p=torch.zeros((len(x),len(m.atoms)),device=x.device,dtype=x.dtype)
        p.scatter_(1,idx,(beta*val).softmax(1))
        return p

    def read(self,u,v,role,k,beta):
        visual=F.normalize((v-self.pmu)@self.pwhite,dim=1)
        raw=(100*(u@(self.draw if role=="sketch" else self.photo).T)).softmax(1)
        out={"u":u,"v":visual,"p":raw}
        if role=="sketch":
            original=self.prior(u,k,beta)
            for tag,p in (("raw",raw.double()),("b1",original)):
                native=(p@self.b1.output_atoms).float()
                out[tag+"_p"]=p.float()
                out[tag+"_unit"]=F.normalize(native,dim=1)
                out[tag+"_length"]=native.norm(dim=1,keepdim=True)
                transformed=native@self.dual
                out[tag+"_dual"]=F.normalize(transformed,dim=1)
                out[tag+"_dual_length"]=transformed.norm(dim=1,keepdim=True)
        else:
            h=F.normalize(u@self.white,dim=1)
            out["h"]=h
            out["one_native"]=u@self.atoms.T
            out["one_dual"]=h@self.dual_atoms.T
        return out


def score(q,g,sl):
    b=q["b1_unit"][sl]@g["u"].T
    dual=q["b1_dual"][sl]@g["h"].T
    v=q["v"][sl]@g["v"].T
    w=q["p"][sl]@g["p"].T
    out={"baseline1":b,"white_b1":.75*b+.25*v,"observed":w*(.75*dual+.25*v),
        "words":w,"old_geometry":.75*dual+.25*v}
    for source in ("b1","raw"):
        p=q[source+"_p"][sl]
        gate=p@g["p"].T
        for metric,vec,target,lenkey,one in (("native","_unit","u","_length","one_native"),
                                             ("dual","_dual","h","_dual_length","one_dual")):
            tag=source+"/"+metric+"/"
            length=q[source+lenkey][sl]
            expected=q[source+vec][sl]@g[target].T
            constant=(p@g[one].T)/length
            assert (constant-expected).abs().max()<3e-5
            # One shared draw c versus two independent c,d drawn from the same p(c|q).
            tied=(p@(g["p"]*g[one]).T)/length
            independent=gate*expected
            out[tag+"single"]=.75*tied+.25*gate*v
            out[tag+"two"]=.75*independent+.25*gate*v
            out[tag+"single_text"]=tied
            out[tag+"two_text"]=independent
            out[tag+"gate"]=gate
            # The detuned pair preserves each photo's vector of word scores.
            # Fewer than two candidate words makes single and two exactly equal.
            perm=(p@(g["p"]*g[one].roll(301,1)).T)/length
            perm_ind=gate*(p@g[one].roll(301,1).T)/length
            out[tag+"wrong_covariance"]=out[tag+"two"]+.75*(perm-perm_ind)
    return out
