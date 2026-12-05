"""Inductive reference signatures; all reference rows are fixed, unlabeled seen photographs."""

import torch
from torch.nn import functional as F

from tf_sbir.text_visual_fusion import TextQuery,check_file


def correlate(x):
    return F.normalize(x-x.mean(1,keepdim=True),dim=1)


def probability(x):
    return F.normalize(x.clamp_min(1e-30),p=1,dim=1)


class FixedPhotos:
    def __init__(self,assets,archive):
        self.model=TextQuery(assets/"constants.pt")
        path=assets/"raw-text-bank.pt"
        check_file(path,"c7ef4b484b47cac539b3127a4f19c7eda3ea48efd7892f4e7e761d43950a0b1e")
        words=torch.load(path,weights_only=True,map_location="cuda")
        self.source=F.normalize(words["source"].float(),dim=1)
        self.target=F.normalize(words["target"].float(),dim=1)
        self.native=archive["native"].cuda()
        self.patch=archive["patch"].cuda()
        self.mass=(100*(self.native@self.target.T)).softmax(1)
        # The Jeffreys half-count keeps all public words supported by a finite reference bank.
        self.prior=probability(self.mass.sum(0,keepdim=True)+.5)
        w,ids=(self.native@self.target.T).topk(8,dim=1)
        read=(30*w).softmax(1)[:,:,None]*self.model.output_atoms.float()[ids]
        self.caption=F.normalize(read.sum(1),dim=1)
        self.anchor_mean=self.patch.mean(0,keepdim=True)

    def read(self,features,role):
        g,p=features["native"],features["patch"]
        sketch=role=="sketch"
        words=self.source if sketch else self.target
        lex=(100*(g@words.T)).softmax(1)
        text=torch.cat([self.model.describe(v)[0] for v in g.split(128)]) if sketch else g
        rv=p@self.patch.T
        rn=text@self.native.T
        caption=text@self.caption.T if sketch else rn
        joint=.75*rn+.25*rv
        semantic=lex@self.mass.T
        # Reference-photo conditional nuisance distribution. Use all reference identities.
        # The prior contributes one public-word half-count per column in M effective draws.
        weights=(30*rv).softmax(1)
        cond=(weights@self.mass)*len(self.native)+.5
        cond=probability(cond)
        corrected=probability(lex/cond)
        globally_corrected=probability(lex/self.prior)
        calibration=.75*(g@self.caption.T)+.25*rv
        offset=(torch.logsumexp(30*calibration,dim=1)-torch.tensor(len(self.native),device=g.device).log())/30
        return {"base":text,"patch":p,"lex":lex,"word_prior":globally_corrected,
                "wrong_prior":probability(lex/self.prior.roll(301,1)),
                "word_conditional":corrected,"centered_patch":F.normalize(p-self.anchor_mean,dim=1),
                "residual_patch":F.normalize(p-weights@self.patch,dim=1),"offset":offset,
                "rv":correlate(rv),"rn":correlate(rn),"joint":correlate(joint),
                "caption":correlate(caption),"word_reference":correlate(semantic),
                "joint_root":(30*joint).softmax(1).sqrt(),"visual_root":(30*rv).softmax(1).sqrt(),
                "joint_uncentered":F.normalize(joint,dim=1)}


def score_batch(q,g,sl):
    def dot(a,b=None):
        return q[a][sl]@g[b or a].T
    b,v=dot("base"),dot("patch")
    old=.75*b+.25*v
    lex=dot("lex")
    rvis=dot("rv")
    jt=dot("joint")
    caption=dot("caption","rn")
    whole_root=dot("joint_root")
    visual_root=dot("visual_root")
    prior_q=dot("word_prior","lex")
    conditional_q=dot("word_conditional","lex")
    conditional_both=dot("word_conditional")
    return {"baseline1":b,"patch_only":v,"previous":old,"public_word_factor":lex*old,
        "relative_images":rvis,"relative_images_b1":.75*b+.25*rvis,
        "centered_image_b1":.75*b+.25*dot("centered_patch"),"residual_image_b1":.75*b+.25*dot("residual_patch"),
        "reference_loglikelihood":(old-g["offset"][None,:])/2,"relative_joint":jt,
        "relative_uncentered":dot("joint_uncentered"),"relative_root":whole_root,
        "relative_root_images_b1":.75*b+.25*visual_root,"relative_text":dot("rn"),
        "paired_caption":caption,"paired_caption_with_image":.75*caption+.25*v,
        "word_reference_to_visual":dot("word_reference","rv"),
        "word_reference_with_image":.75*dot("word_reference","rv")+.25*v,
        "prior_words_alone":prior_q,"prior_joint":prior_q*old,"prior_without_image":prior_q*b,
        "prior_shuffled":dot("wrong_prior","lex")*old,
        "conditional_words_alone":conditional_q,"conditional_joint":conditional_q*old,
        "conditional_both":conditional_both*old,"conditional_without_image":conditional_q*b,
        "relative_and_public_words":lex*(.75*b+.25*rvis),
        "relative_text_and_visual":.75*dot("rn")+.25*rvis,
        "wrong_reference":q["joint"][sl].roll(971,1)@g["joint"].T}
