"""Text-selected neuron ablation as a circuit-surgery prior-art control."""
import torch

class DomainCircuit:
    def __init__(self,model,drawing,photo,layer=9):
        visual=model.visual;blocks=visual.transformer.resblocks
        output=blocks[layer].mlp.c_proj.weight.float().T
        maps=[]
        for block in list(blocks)[layer+1:]:
            centered=output-output.mean(-1,keepdim=True)
            values=centered*block.ln_1.weight.float()
            width=values.shape[-1]
            values=values@block.attn.in_proj_weight[2*width:].float().T
            values=values@block.attn.out_proj.weight.float().T
            maps.append(values)
        downstream=sum(maps)
        downstream=downstream-downstream.mean(-1,keepdim=True)
        decoded=(downstream*visual.ln_post.weight.float())@visual.proj.float()
        domain=(drawing-photo).mean(0)
        content=(drawing+photo)/2
        content=content-content.mean(0)
        numerator=(decoded@domain).abs()
        denominator=(decoded@content.T).square().mean(-1).sqrt().clamp_min(1e-8)
        self.ratio=numerator/denominator
        self.order=self.ratio.argsort(descending=True)
        self.random=torch.randperm(len(self.order),device='cuda',generator=torch.Generator(device='cuda').manual_seed(42))
        self.indices=None
        self.handle=blocks[layer].mlp.gelu.register_forward_hook(self.hook)

    def set(self,mode,count):
        self.indices=None if mode=='native' else (self.order if mode=='domain' else self.random)[:count]

    def hook(self,module,args,output):
        if self.indices is None:return output
        altered=output.clone();altered[:,:,self.indices]=0
        return altered

    def close(self):self.handle.remove()
