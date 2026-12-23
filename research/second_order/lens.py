"""Aggregate second-order lens with observed LayerNorm scales and routing.

Implements the layer-summed neuron pathway in Gandelsman et al., ICLR 2025.
This is a prior-art diagnostic, not a novel retrieval method.
"""
import torch
from torch.nn.functional import linear

class SecondOrderLens:
    def __init__(self,model,layers=(8,9,10)):
        self.model=model;self.layers=layers;self.source={};self.paths={};self.hooks=[]
        for j,b in enumerate(model.visual.transformer.resblocks):
            self.hooks.append(b.ln_1.register_forward_pre_hook(self.capture_scale(j)))
            self.hooks.append(b.attn.register_forward_hook(self.route(j,b.ln_1)))
            if j in layers:self.hooks.append(b.mlp.register_forward_hook(self.capture_source(j)))
        self.hooks.append(model.visual.ln_post.register_forward_pre_hook(self.post))

    def capture_scale(self,j):
        def hook(module,args):
            if j==0:self.source={};self.paths={}
            self.scale=(args[0].float().var(-1,unbiased=False,keepdim=True)+module.eps).sqrt()
        return hook

    def capture_source(self,j):
        def hook(module,args,output):
            self.source[j]=output.float()-module.c_proj.bias.float()
            self.paths[j]=torch.zeros_like(output[0],dtype=torch.float32)
        return hook

    def route(self,j,ln):
        def hook(module,args,output):
            if not self.source:return
            x=args[0].float();length,batch,width=x.shape
            heads=module.num_heads;d=width//heads
            q,k,_=linear(x,module.in_proj_weight.float(),module.in_proj_bias.float()).chunk(3,-1)
            reshape=lambda a:a.permute(1,0,2).reshape(batch,length,heads,d).permute(0,2,1,3)
            attention=(reshape(q)[:,:,0:1]@reshape(k).transpose(-1,-2)/d**.5).softmax(-1)
            for layer,message in self.source.items():
                centered=message-message.mean(-1,keepdim=True)
                value=linear(centered/self.scale*ln.weight.float(),module.in_proj_weight[2*width:].float())
                pooled=(attention@reshape(value)).squeeze(2).reshape(batch,width)
                self.paths[layer]+=linear(pooled,module.out_proj.weight.float())
        return hook

    def post(self,module,args):
        scale=(args[0].float().var(-1,unbiased=False,keepdim=True)+module.eps).sqrt()
        self.features={}
        for layer,value in self.paths.items():
            centered=value-value.mean(-1,keepdim=True)
            self.features[str(layer)]=(centered/scale*module.weight.float())@self.model.visual.proj.float()
        self.features['sum']=sum(self.features.values())

    def close(self):
        for handle in self.hooks:handle.remove()
