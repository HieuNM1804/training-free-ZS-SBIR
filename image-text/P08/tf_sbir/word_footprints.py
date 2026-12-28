"""Define a public word by the fixed seen RGB photos on which it is active."""

import torch
from torch.nn import functional as F


def column_frame(prob,center=False,root=False):
    x=prob.sqrt() if root else prob
    if center:x=x-x.mean(0,keepdim=True)
    return F.normalize(x,dim=0)


class Footprints:
    def __init__(self,ref):
        self.ref=ref
        p=ref.mass
        # Describe the same reference photos through the two approved domain prompts.
        s=(100*(ref.native@ref.source.T)).softmax(1)
        rp=column_frame(p,root=True)
        cp=column_frame(p,center=True)
        cs=column_frame(s,center=True)
        self.grams={"same_root":rp.T@rp,"cross_root":column_frame(s,root=True).T@rp,
                    "same_corr":cp.T@cp,"cross_corr":cs.T@cp}
        assert (self.grams["same_root"].diag()-1).abs().max()<1e-4
        self.grams["shuffled"]=self.grams["cross_corr"].roll((301,301),dims=(0,1))
        self.mean_p=p.mean(0)
        self.columns=cp

    def read(self,features,role):
        r=self.ref;u,v=features["native"],features["patch"];sk=role=="sketch"
        pr=(100*(u@(r.source if sk else r.target).T)).softmax(1)
        t=torch.cat([r.model.describe(x)[0] for x in u.split(128)]) if sk else u
        visual=v@r.patch.T if sk else u@r.native.T
        cv=F.normalize(visual-visual.mean(1,keepdim=True),dim=1)@self.columns
        confirmed=(pr.clamp_min(1e-30).log()+30*cv).softmax(1)
        term=pr@r.mass.T
        direct=.75*(t@r.native.T)+.25*(v@r.patch.T)
        corr=(F.normalize(term-term.mean(1,keepdim=True),dim=1)*
              F.normalize(direct-direct.mean(1,keepdim=True),dim=1)).sum(1).clamp(0,1)
        out={"t":t,"v":v,"words":pr,"supported":confirmed,"visual_words":F.normalize(cv,dim=1),
             "reliability":corr.square(),"chance":pr@self.mean_p}
        if sk:
            out.update({k:pr@gram for k,gram in self.grams.items()})
        return out


def scores(q,g,sl):
    b=q["t"][sl]@g["t"].T;v=q["v"][sl]@g["v"].T
    geom=.75*b+.25*v
    exact=q["words"][sl]@g["words"].T
    relq=q["reliability"][sl,None];rel=relq*g["reliability"][None,:]
    chance=q["chance"][sl,None]
    vis=q["visual_words"][sl]@g["visual_words"].T
    support=q["words"][sl]@g["supported"].T
    out={"baseline1":b,"previous":geom,"words_only":exact,"public_word_factor":exact*geom,
         "open_query":((1-relq)*chance+relq*exact)*geom,"open_pair":((1-rel)*chance+rel*exact)*geom,
         "visual_read_b1":.75*b+.25*vis,"supported_photo":support*geom,
         "supported_both":(q["supported"][sl]@g["supported"].T)*geom,
         "supported_only":support,"supported_no_visual":support*b}
    for k in ("same_root","cross_root","same_corr","cross_corr","shuffled"):
        named=q[k][sl]@g["words"].T
        out[k]=named*geom
        if k in ("cross_root","cross_corr"):
            out[k+"_alone"]=named
            out[k+"_no_visual"]=named*b
    return out
