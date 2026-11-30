import torch
import torch.nn.functional as F

class Reader:
    def __init__(self,model):
        self.v=model.visual;p=self.v.positional_embedding.detach()
        self.permutation=torch.randperm(49,generator=torch.Generator().manual_seed(137)).to(p.device)
        self.positions=dict(native=p,
            mean_position=torch.cat((p[:1],p[1:].mean(0,keepdim=True).expand(49,-1))),
            zero_position=torch.cat((p[:1],torch.zeros_like(p[1:]))),
            permuted_position=torch.cat((p[:1],p[1:][self.permutation])))

    def read_tokens(self,tokens,position):
        v=self.v;cls=v.class_embedding[None,None,:].expand(len(tokens),1,-1)
        z=v.ln_pre(torch.cat((cls,tokens),1)+position)
        z=v.transformer(z.permute(1,0,2)).permute(1,0,2)
        return F.normalize(v.ln_post(z[:,0])@v.proj,dim=-1)

    @torch.inference_mode()
    def __call__(self,x,mode):
        tokens=self.v.conv1(x).flatten(2).permute(0,2,1)
        return self.read_tokens(tokens,self.positions[mode])

    @torch.inference_mode()
    def verify(self):
        rng=torch.Generator().manual_seed(42)
        x=torch.randn(2,49,768,generator=rng).to(self.v.conv1.weight.device)
        errors={}
        for name in ['mean_position','zero_position']:
            a=self.read_tokens(x,self.positions[name]);b=self.read_tokens(x[:,self.permutation],self.positions[name])
            errors[name+'_patch_permutation']=float((a-b).abs().max())
        a=self.read_tokens(x,self.positions['native'])
        b=self.read_tokens(x[:,self.permutation],self.positions['permuted_position'])
        errors['joint_patch_position_permutation']=float((a-b).abs().max())
        assert max(errors.values())<2e-6,errors
        for p in self.positions.values():assert torch.equal(p[0],self.positions['native'][0])
        return errors
