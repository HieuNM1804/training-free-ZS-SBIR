"""Conditional match likelihood and cue precision measured against a fixed seen-photo bank."""

import torch
from torch.nn import functional as F


class ReferenceLikelihood:
    def __init__(self,ref):
        self.ref=ref
        self.count=len(ref.mass)
        n=self.count
        self.freq=ref.mass.mean(0)
        self.text_moment=ref.mass.T@ref.caption/n
        self.visual_moment=ref.mass.T@ref.patch/n
        self.word_read=ref.target

    def read(self,data,role):
        u,v=data["native"],data["patch"]
        r=self.ref
        sketch=role=="sketch"
        if sketch:t=torch.cat([r.model.describe(x)[0] for x in u.split(128)])
        else:t=u
        p=(100*(u@(r.source if sketch else r.target).T)).softmax(1)
        # Positive joint kernel is 2*P(same word)*(1+cosine)/2. The half-count is one
        # Jeffreys pseudo-observation for each public word with zero directional evidence.
        z=p@self.freq
        pos=z+.75*((p@self.text_moment)*u).sum(1)+.25*((p@self.visual_moment)*v).sum(1)
        n=self.count;k=len(self.freq)
        base=(n*z+.5)/(n+.5*k)
        joint=(n*pos+.5)/(n+.5*k)
        lower=.5/(n+.5*k)
        assert base.min()>=lower and joint.min()>=lower
        a=(t@r.native.T) if sketch else (u@r.caption.T)
        b=v@r.patch.T
        ar=a-a.mean(1,keepdim=True);br=b-b.mean(1,keepdim=True)
        va=ar.square().mean(1);vb=br.square().mean(1);cov=(ar*br).mean(1)
        da=1-a.mean(1);db=1-b.mean(1)
        # The two-dimensional nonnegative matched filter. A suppressed cue has negative
        # unconstrained gain after the other cue explains its expected response.
        wa=(vb*da-cov*db).clamp_min(0);wb=(va*db-cov*da).clamp_min(0)
        weight=wb/(wa+wb).clamp_min(1e-20)
        diagonal=(db/vb.clamp_min(1e-20))/((da/va.clamp_min(1e-20))+(db/vb.clamp_min(1e-20)))
        vis=(v@r.patch.T) if sketch else (u@r.native.T)
        near=(30*vis).softmax(1)
        local=near@r.mass
        enriched=F.normalize(p*(local/self.freq.clamp_min(1e-30)),p=1,dim=1)
        wrong=F.normalize(p*((near@r.mass.roll(971,0))/self.freq.clamp_min(1e-30)),p=1,dim=1)
        return {"t":t,"v":v,"p":p,"ground":enriched,"wrong":wrong,"den":joint,"lexden":base,
            "bound":torch.full_like(z,lower),"weight":weight,"diag":diagonal}


def scores(q,g,sl):
    b=q["t"][sl]@g["t"].T; v=q["v"][sl]@g["v"].T
    pair=q["p"][sl]@g["p"].T
    raw=.75*b+.25*v
    pos=(1+raw)/2
    z=g["den"][None,:];lex=g["lexden"][None,:];low=g["bound"][None,:]
    w=q["weight"][sl,None];h=g["weight"][None,:]
    sym=((1-w)*(1-h)).sqrt()*b+(w*h).sqrt()*v
    adapt=(1-w)*b+w*v
    dw=q["diag"][sl,None];diag=(1-dw)*b+dw*v
    grounded=q["p"][sl]@g["ground"].T
    return {"baseline1":b,"patch":v,"previous":raw,"public_word_factor":pair*raw,"words":pair,
        "likelihood_uncalibrated":pair*pos,"lexical_null":pair*pos*low/lex,
        "joint_null":pair*pos*low/z,"joint_null_sqrt":pair*pos*(low/z).sqrt(),
        "joint_signed_sqrt":pair*raw*(low/z).sqrt(),"no_visual_null":pair*(1+b)/2*(low/z).sqrt(),
        "lexical_null_sqrt":pair*pos*(low/lex).sqrt(),
        "open_set":.5*(low+pair*low/lex)*raw,
        "matched":adapt,"matched_diagonal":diag,"matched_symmetric":sym,
        "matched_words":pair*adapt,"matched_symmetric_words":pair*sym,"equal_words":pair*(b+v)/2,
        "no_text_words":pair*v,"no_visual_words":pair*b,"ground_photo":grounded*raw,
        "ground_matched":grounded*adapt,"ground_both":(q["ground"][sl]@g["ground"].T)*raw,
        "ground_only":grounded,"ground_no_visual":grounded*b,"wrong_ground":(q["p"][sl]@g["wrong"].T)*raw}
