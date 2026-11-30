import torch
from torch.nn.functional import normalize
from reference_core import global_cosine_gram_mse_drift,median_exponential_gate,expand_patch_coefficients,gated_endpoint_update
from checks import fixture

class Reader:
    def __init__(self,model):self.v=model.visual

    def blocks(self,x,start,stop):
        for block in self.v.transformer.resblocks[start:stop]:x=block(x)
        return x

    @torch.inference_mode()
    def __call__(self,images,mode):
        v=self.v;x=v.conv1(images).flatten(2).permute(0,2,1)
        cls=v.class_embedding[None,None,:].expand(len(images),1,-1)
        x=v.ln_pre(torch.cat((cls,x),1)+v.positional_embedding).permute(1,0,2)
        endpoint=self.blocks(x,0,8);anchor=self.blocks(endpoint,8,12)
        self.diagnostics=[]
        if mode=='native':return normalize(v.ln_post(anchor[0])@v.proj,dim=-1)
        anchor_patches=v.ln_post(anchor[1:].permute(1,0,2))
        current=endpoint
        for step in range(2):
            proposal=self.blocks(current,6,8)
            final=self.blocks(proposal,8,12)
            patches=v.ln_post(final[1:].permute(1,0,2))
            drift,valid=global_cosine_gram_mse_drift(patches,anchor_patches)
            gate=median_exponential_gate(drift,valid);coeff=.56*gate
            if mode=='ungated':coeff=torch.ones_like(coeff)
            elif mode=='uniform':coeff=coeff.mean(1,keepdim=True).expand_as(coeff)
            elif mode=='shifted':coeff=coeff.roll(17,1)
            elif mode!='gram':raise ValueError(mode)
            full=expand_patch_coefficients(coeff,valid,n_storage_tokens=0)
            assert torch.isfinite(full).all() and full.min()>=0 and full.max()<=1
            current=gated_endpoint_update(current.permute(1,0,2),proposal.permute(1,0,2),full).permute(1,0,2)
            self.diagnostics.append(torch.stack([drift,coeff],-1).cpu())
        final=self.blocks(current,8,12)
        self.diagnostics=torch.stack(self.diagnostics,1)
        return normalize(v.ln_post(final[0])@v.proj,dim=-1)

    def verify(self):return fixture()
