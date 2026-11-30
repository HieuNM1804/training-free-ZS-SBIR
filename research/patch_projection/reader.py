import torch
import torch.nn.functional as F

class Reader:
    def __init__(self,model):
        self.v=model.visual
        w=self.v.conv1.weight.detach()
        self.pi=w.reshape(*w.shape[:2],16,2,16,2).sum((3,5))
        self.linear=F.interpolate(w,size=(16,16),mode='bilinear',align_corners=False)
        p=self.v.positional_embedding.detach()
        grid=F.interpolate(p[1:].T.reshape(1,-1,7,7),size=(14,14),mode='bilinear',align_corners=False)
        self.position=torch.cat((p[:1],grid.flatten(2).squeeze(0).T))

    @torch.inference_mode()
    def __call__(self,x,mode):
        v=self.v
        if mode=='enlarged':x=F.interpolate(x,size=(448,448),mode='bilinear',align_corners=False)
        weight=self.pi if mode=='pi' else self.linear if mode=='linear' else v.conv1.weight
        stride=weight.shape[-1];z=F.conv2d(x,weight,stride=stride).flatten(2).permute(0,2,1)
        cls=v.class_embedding[None,None,:].expand(len(x),1,-1)
        z=torch.cat((cls,z),dim=1)
        position=v.positional_embedding if mode=='native' else self.position
        z=v.ln_pre(z+position)
        z=v.transformer(z.permute(1,0,2)).permute(1,0,2)
        return F.normalize(v.ln_post(z[:,0])@v.proj,dim=-1)

    def verify(self):
        w=self.v.conv1.weight.detach().cpu().double()
        basis=torch.eye(1024,dtype=torch.float64).reshape(1024,1,32,32)
        R=F.interpolate(basis,size=(16,16),mode='bilinear',align_corners=False).reshape(1024,256).T
        P=torch.linalg.pinv(R.T)
        reference=(w.flatten(2)@P.T).reshape_as(self.pi.cpu())
        error=float((reference-self.pi.cpu().double()).abs().max());assert error<2e-6
        rng=torch.Generator().manual_seed(137)
        small=torch.randn(3,3,16,16,generator=rng,dtype=torch.float64)
        large=small.repeat_interleave(2,-1).repeat_interleave(2,-2)
        a=F.conv2d(small,reference);b=F.conv2d(large,w)
        token=float((a-b).abs().max());assert token<2e-10
        proportional=float((self.pi-4*self.linear).abs().max());assert proportional<2e-6
        return dict(pi_weight_error=error,block_constant_token_error=token,linear_scale_error=proportional)
