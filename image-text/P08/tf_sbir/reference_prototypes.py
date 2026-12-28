"""Compare public names by the appearance of all seen photos on which the frozen model reads them."""

import torch
from torch.nn import functional as F


def gaussian_overlap(mean,var):
    # Hellinger inner product between diagonal Gaussian densities. Evaluate in double for stability.
    mean,var=mean.double(),var.double().clamp_min(1e-12)
    logvar=var.log()
    parts=[]
    for i in range(0,len(mean),24):
        s=slice(i,i+24)
        av=(var[s,None,:]+var[None,:,:])/2
        quad=((mean[s,None,:]-mean[None,:,:]).square()/av).sum(2)/8
        ratio=(av.log()-.5*(logvar[s,None,:]+logvar[None,:,:])).sum(2)/2
        parts.append((-quad-ratio).clamp(max=0).exp().float())
    h=torch.cat(parts)
    assert (h.diag()-1).abs().max()<2e-6 and (h-h.T).abs().max()<2e-6
    return h


class Prototypes:
    def __init__(self,r):
        self.ref=r
        # Every reference photo contributes once, including repeated byte-identical files.
        weights=r.mass.double()
        weights=weights.T/weights.sum(0).clamp_min(1e-30)[:,None]
        self.mu={};self.grams={}
        for k,x in (("native",r.native),("patch",r.patch)):
            x=x.double()
            mu=weights@x
            var=(weights@x.square()-mu.square()).clamp_min(1e-12)
            self.mu[k]=mu.float()
            self.grams[k+"_gauss"]=gaussian_overlap(mu,var)
            direction=F.normalize((mu-x.mean(0)).float(),dim=1)
            cos=direction@direction.T
            self.grams[k+"_angular"]=(30*(cos-1)).clamp(max=0).exp()
        self.grams["wrong"]=self.grams["native_gauss"].roll((301,301),dims=(0,1))

    def read(self,data,role):
        r=self.ref;u,v=data["native"],data["patch"]
        sk=role=="sketch"
        p=(100*(u@(r.source if sk else r.target).T)).softmax(1)
        t=torch.cat([r.model.describe(x)[0] for x in u.split(128)]) if sk else u
        m=self.mu["patch"];m2=m.square().sum(1)
        supported=v@F.normalize(m,dim=1).T
        va=(30*supported).softmax(1)
        vm=v@m.T
        norm=(1-2*vm+m2).clamp_min(1e-8).sqrt()
        out={"t":t,"v":v,"p":p,"vr":va.sqrt()/norm,"r":p/norm,"vm":vm,
             "m2":m2.expand(len(v),-1),"proxy":F.normalize(p@m,dim=1)}
        if sk:out.update({k:p@h for k,h in self.grams.items()})
        return out


def scores(q,g,sl):
    dot=lambda k:q[k][sl]@g[k].T
    b=dot("t");v=dot("v");p=dot("p");f=.75*b+.25*v
    def residual(key):
        x,y=q[key][sl],g[key]
        return ((x@y.T)*v - (x*q["vm"][sl])@y.T - x@(y*g["vm"]).T + (x*q["m2"][sl])@y.T)
    rr=residual("r");raw_visual=residual("vr")
    out={"baseline1":b,"previous":f,"public_word_factor":p*f,"public_words":p,
        "visual_vlad_b1":.75*b+.25*raw_visual,"visual_vlad_only":raw_visual,
        "named_residual":.75*p*b+.25*rr,"residual_only":rr,"prototype_only":dot("proxy"),
        "prototype_b1":.75*b+.25*dot("proxy"),"named_no_image":p*b}
    for k in ("native_gauss","patch_gauss","native_angular","patch_angular","wrong"):
        h=q[k][sl]@g["p"].T
        out[k]=h*f
        if k in ("native_gauss","patch_gauss"):
            out[k+"_alone"]=h;out[k+"_no_image"]=h*b
    return out
