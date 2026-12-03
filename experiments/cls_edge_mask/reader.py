import torch
from torch.nn.functional import linear,normalize

class Reader:
    def __init__(self,model,source=None):
        self.model=model;self.mode='native';self.handles=[];self.geometry=[];self.mass=[]
        for i,block in enumerate(model.visual.transformer.resblocks):
            self.handles.append(block.register_forward_pre_hook(self.pre))
            self.handles.append(block.attn.register_forward_hook(self.hook(i)))

    def pre(self,module,args):
        x=args[0];u=normalize(x,dim=-1);p=u[1:];norm=x[1:].norm(dim=-1)
        align=(p*u[:1]).sum(-1).mean(0)
        pair=(p.sum(0).square().sum(-1)-49)/(49*48)
        ratio=norm.max(0).values/norm.median(0).values
        self.geometry.append(torch.stack([align,pair,ratio],-1))

    def hook(self,index):
        def modify(module,args,output):
            x=args[0];length,n,width=x.shape
            projected=linear(x,module.in_proj_weight,module.in_proj_bias)
            q,k,v=projected.reshape(length,n,3,12,64).permute(2,1,3,0,4).unbind(0)
            logits=(q@k.transpose(-1,-2))/8
            probability=logits.softmax(-1)
            self.mass.append(probability[:,:,1:,0].mean((1,2)))
            if self.mode=='native' or (self.mode=='terminal' and index!=11):return output
            if self.mode=='zero_broadcast':
                delta=probability[:,:,1:,:1]*v[:,:,:1]
                delta=delta.permute(2,0,1,3).reshape(49,n,width)
                patches=output[0][1:]-linear(delta,module.out_proj.weight,None)
            else:
                conditional=logits[:,:,1:,1:].softmax(-1)
                response=(conditional@v[:,:,1:]).permute(2,0,1,3).reshape(49,n,width)
                patches=linear(response,module.out_proj.weight,module.out_proj.bias)
            return (torch.cat([output[0][:1],patches],0),output[1])
        return modify

    def close(self):
        for handle in self.handles:handle.remove()

    @torch.inference_mode()
    def __call__(self,pixels,verify=False):
        features={};observations={};checks={}
        for mode in ['native','mask_cls_edge','zero_broadcast']:
            self.mode=mode;self.geometry=[];self.mass=[]
            features[mode]=normalize(self.model.encode_image(pixels),dim=-1)
            observations[mode+'_geometry']=torch.stack(self.geometry,1)
            observations[mode+'_cls_mass']=torch.stack(self.mass,1)
        if verify:
            self.mode='terminal';self.geometry=[];self.mass=[]
            terminal=normalize(self.model.encode_image(pixels),dim=-1)
            checks['terminal_feature']=float((terminal-features['native']).abs().max())
            assert checks['terminal_feature']==0,checks
        self.mode='native'
        return features,observations,checks
