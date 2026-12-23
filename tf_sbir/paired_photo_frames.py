"""Read the same fixed reference identities as B1-compatible descriptions and as RGB images."""

import torch
from torch.nn import functional as F

from tf_sbir.fixed_photo_reference import probability


class PairedFrame:
    """Factor the dot product of two  M-dimensional relative signatures into a small exact dot."""
    def __init__(self,left,right):
        self.means=[x.double().mean(0) for x in (left,right)]
        a,b=[x.double()-mu for x,mu in zip((left,right),self.means)]
        self.cov=[x.T@x/len(x) for x in (a,b)]
        self.inv=[]
        for cov in self.cov:
            eig,axes=torch.linalg.eigh(cov.cpu())
            # Ridge equals the average variance along an ambient direction. No fitted coefficient.
            self.inv.append(((axes*(eig.clamp_min(0)+eig.mean()).rsqrt())@axes.T).to(left.device))
        self.cross=a.T@b/len(a)

    def read(self,x,side):
        z=(x.double()-self.means[side])@self.inv[side]
        length=((z@self.cov[side])*z).sum(1,keepdim=True).clamp_min(1e-24).sqrt()
        return ((z@self.cross if side==0 else z)/length).float()


class PairedPhotos:
    def __init__(self,reference):
        self.ref=reference
        self.text_to_rgb=PairedFrame(reference.caption,reference.native)
        self.patch_to_rgb=PairedFrame(reference.patch,reference.native)
        self.global_shift=(reference.caption-reference.native).mean(0)
        self.frequency=reference.mass.mean(0,keepdim=True).clamp_min(1e-30)

    def read(self,data,role):
        u,v=data["native"],data["patch"]
        r=self.ref
        is_query=role=="sketch"
        raw=r.source if is_query else r.target
        posterior=(100*(u@raw.T)).softmax(1)
        if is_query:
            desc=torch.cat([r.model.describe(x)[0] for x in u.split(128)])
        else:
            w,i=(u@r.target.T).topk(8,dim=1)
            desc=F.normalize(((30*w).softmax(1)[:,:,None]*r.model.output_atoms.float()[i]).sum(1),dim=1)
        text_support=(30*(desc@r.caption.T)).softmax(1)
        visual_support=(30*(u@r.native.T)).softmax(1)
        delta=r.caption-r.native
        # For a photo: carry its displacement from seen RGB photos onto descriptions of those same photos.
        local=F.normalize(u+visual_support@delta,dim=1)
        moved_query=F.normalize(desc-text_support@delta,dim=1)
        shuffled=F.normalize(u+visual_support@(r.caption.roll(971,0)-r.native),dim=1)
        residual=F.normalize(v-text_support@r.patch,dim=1)
        replaced=F.normalize(desc+u-text_support@r.native,dim=1)
        similarity=(v@r.patch.T) if is_query else (u@r.native.T)
        evidence={}
        for tau in (30,100):
            mass=(tau*similarity).softmax(1)
            odds=(mass@r.mass)/self.frequency
            evidence["ground"+str(tau)]=probability(posterior*odds)
            if tau==30:
                noise=(mass@r.mass.roll(971,0))/self.frequency
                evidence["unpaired"]=probability(posterior*noise)
                evidence["support"]=probability(odds)
        return {**evidence,"u":u,"v":v,"desc":desc,"words":posterior,"local":local,"q_to_photo":moved_query,
                "global":F.normalize(u+self.global_shift,dim=1),"wrong":shuffled,"residual":residual,
                "replace":replaced,"caption_frame":self.text_to_rgb.read(desc if is_query else u,0 if is_query else 1),
                "visual_frame":self.patch_to_rgb.read(v if is_query else u,0 if is_query else 1)}


def candidates():
    return ["previous","public_word_factor","gallery_displacement","query_displacement","conditional_residual",
            "description_residual","paired_text_frame","paired_visual_frame","gallery_word_factor",
            "residual_word_factor","replaced_gallery","ground_photo30","ground_both30","ground_query30",
            "ground_photo100","ground_both100"]


def score(q,g,sl):
    def dot(a,b=None):return q[a][sl]@g[b or a].T
    b=dot("desc","u");v=dot("v");w=dot("words")
    d=dot("desc","local");res=dot("residual")
    shift=.75*d+.25*v
    conditional=.75*b+.25*res
    old=.75*b+.25*v
    return {"baseline1":b,"previous":old,"public_word_factor":w*old,
        "gallery_displacement":shift,"query_displacement":.75*dot("q_to_photo","u")+.25*v,
        "global_displacement":.75*dot("desc","global")+.25*v,"incorrect_pair":.75*dot("desc","wrong")+.25*v,
        "gallery_text_only":d,"image_only":v,"conditional_residual":conditional,"residual_only":res,
        "description_only":dot("desc"),"description_residual":.75*dot("desc")+.25*res,
        "paired_text_frame":.75*dot("caption_frame")+.25*v,
        "paired_visual_frame":.75*b+.25*dot("visual_frame"),"gallery_word_factor":w*shift,
        "residual_word_factor":w*conditional,"replaced_gallery":.75*dot("desc","replace")+.25*v,
        "ground_photo30":dot("words","ground30")*old,"ground_both30":dot("ground30")*old,
        "ground_query30":dot("ground30","words")*old,"ground_photo100":dot("words","ground100")*old,
        "ground_both100":dot("ground100")*old,"ground_without_image":dot("ground30")*b,
        "ground_names_only":dot("ground30"),"ground_shuffled":dot("unpaired")*old,
        "visual_context_alone":dot("support")*old}
