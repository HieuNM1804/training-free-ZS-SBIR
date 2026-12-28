"""Transfer a paired readout difference using only individual comparisons to fixed seen photographs."""

import torch
from torch.nn import functional as F


def source_code(model,u):
    q=F.normalize(u.double(),dim=1)
    q=F.normalize(q-(q@model.domain)@model.domain.T,dim=1)
    q=F.normalize(q-(q@model.common)@model.common.T,dim=1)
    return F.normalize((q@model.input_basis)*model.input_scale,dim=1).float()


def photo_metric(a):
    mu=a.double().mean(0,keepdim=True)
    centered=a.double()-mu
    eig,axes=torch.linalg.eigh((centered.T@centered/len(a)).cpu())
    e=(eig.clamp_min(0)+eig.mean()).sqrt()
    return mu.float(),((axes/e)@axes.T).float().to(a.device),((axes*e)@axes.T).float().to(a.device)


class Analogy:
    def __init__(self,ref):
        self.r=ref
        self.s=ref.source;self.p=ref.target
        self.b1_atoms=ref.model.atoms.float()
        self.source_bank=torch.cat([source_code(ref.model,x) for x in ref.native.split(256)])
        self.globals=[x.mean(0,keepdim=True) for x in (ref.native,ref.patch,self.source_bank)]
        self.mu,self.white,self.dual=photo_metric(ref.native)
        self.vmu,self.vwhite,_=photo_metric(ref.patch)

    def read(self,data,role):
        r=self.r
        u,v=data["native"],data["patch"]
        sk=role=="sketch"
        t=torch.cat([r.model.describe(x)[0] for x in u.split(128)]) if sk else u
        raw=(100*(u@(self.s if sk else self.p).T)).softmax(1)
        z=source_code(r.model,u)
        dist=(v@r.patch.T) if sk else (u@r.native.T)
        w=(30*dist).softmax(1)
        au=w@r.native;av=w@r.patch;az=w@self.source_bank
        mu,mv,mz=self.globals
        dst=100*(au@self.p.T);bq=30*(z@self.b1_atoms.T)
        native=(100*((u-au)@self.s.T)+dst).softmax(1)
        patch=(100*((v-av)@self.s.T)+dst).softmax(1)
        b1=(bq-30*(az@self.b1_atoms.T)+dst).softmax(1)
        ids=bq.topk(8,dim=1).indices
        b18=torch.zeros_like(b1).scatter_(1,ids,b1.gather(1,ids))
        b18=F.normalize(b18,p=1,dim=1)
        global_patch=(100*((v-mv)@self.s.T+mu@self.p.T)).softmax(1)
        global_b1=(bq-30*(mz@self.b1_atoms.T)+100*(mu@self.p.T)).softmax(1)
        wrong_dst=100*((w@r.native.roll(971,0))@self.p.T)
        wrong=(bq-30*(az@self.b1_atoms.T)+wrong_dst).softmax(1)
        # Inverse direction for candidate photo features, expressed in drawing-prompt coordinates.
        reverse=(100*((u-au)@self.p.T+au@self.s.T)).softmax(1)
        half=(50*(u@self.s.T+(u-au)@self.s.T+au@self.p.T)).softmax(1) if sk else (
              50*(u@self.p.T+(u-au)@self.p.T+au@self.s.T)).softmax(1)
        return {"t":t,"v":v,"p":raw,"native":native,"patch":patch,"b1":b1,"eight":b18,
             "wrong":wrong,"global_patch":global_patch,"global_b1":global_b1,"reverse":reverse,"half":half,
             "wv":F.normalize((v-self.vmu)@self.vwhite,dim=1),
             "wt":F.normalize(t@self.dual,dim=1) if sk else F.normalize(u@self.white,dim=1),
             "wc":F.normalize(t@self.dual,dim=1) if sk else F.normalize((u-self.mu)@self.white,dim=1)}


def scores(q,g,sl):
    def dot(a,b=None):return q[a][sl]@g[b or a].T
    text=dot("t");v=dot("v");joint=.75*text+.25*v
    p=dot("p");vv=dot("wv")
    d={"baseline1":text,"previous":joint,"public_word_factor":p*joint,"words":p,
       "white_image":vv,"white_b1":.75*text+.25*vv,"white_dual":.75*dot("wt")+.25*vv,
       "white_dual_centered":.75*dot("wc")+.25*vv,"white_public_words":p*(.75*text+.25*vv),
       "white_dual_public_words":p*(.75*dot("wt")+.25*vv),"reverse":dot("p","reverse")*joint,"half":dot("half")*joint}
    for k in ("native","patch","b1","eight","wrong","global_patch","global_b1"):
        m=dot(k,"p")
        d[k]=m*joint
        if k in ("native","patch","b1"):
            d[k+"_alone"]=m
            d[k+"_no_image"]=m*text
    return d
