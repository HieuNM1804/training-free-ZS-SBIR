from study import *
class Witness(Readouts):
    names=['FP','first','predict','foil','gain','gain_top5','gain_att','foil_att','gain_mix','foil_mix','reverse_mix','active_mix']
    def __init__(self,v):
        super().__init__(v)
        idx=t.arange(49,device='cuda');self.grid=idx;self.receive=(idx%2==0);self.allowed=(idx[:,None]%2!=idx[None,:]%2)
        self.base=v.ln_pre(v.positional_embedding[1:]);self.white=self.begin(t.full((1,224,224,3),255,dtype=t.uint8,device='cuda'))[1:,0]
        self.B=self.L[0];self.bq,self.bk,self.bv=self.B.attn.in_proj_weight.chunk(3);self.qb=self.B.attn.in_proj_bias[:768]
        self.query=self.head(F.linear(self.B.ln_1(self.base),self.bq,self.qb))
        self.empty=self.B.ln_1(self.white)
    def head(self,z):return z.reshape(49,12,64).transpose(0,1)
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('single RGB input')
        x=self.begin(rgb[None]);h=self.B.ln_1(x[1:,0]);strength=(h-self.empty).norm(dim=1)
        k=self.head(F.linear(h,self.bk));v=self.head(F.linear(h-self.empty,self.bv))
        # A receiver gets positional information only. Its own content is never used in source weights or values.
        w=((self.query@k.transpose(-1,-2))/8).masked_fill(~self.allowed,-t.inf).softmax(2)
        pred=w@v;target=unit(v);order=(strength/(1+strength)+2*self.receive).argsort()
        # Cyclic shift inside each complementary group, sorted by amount of ink.
        perm=t.cat([order[:24].roll(1),order[24:].roll(1)])[order.argsort()];foil=target[:,perm]
        # LOO decrease in cosine for every source patch. Accumulate across active targets.
        contrib=unit(pred[:,:,None]-w[:,:,:,None]*v[:,None]);change=unit(pred)[:,:,None]-contrib
        valid=(strength>0.05).float();score=(change*valid[None,:,None,None])
        true=(score*target[:,:,None]).sum(-1).mean((0,1));fake=(score*foil[:,:,None]).sum(-1).mean((0,1))
        gap=true-fake;diag=(((unit(pred)*(target-foil)).sum(-1)).mean(0)*valid).sum()/valid.sum().clamp_min(1)
        for b in self.L[:11]:x=b(x)
        a,u=self.read(x);f=self.message(self.pool(a,u));p=self.message(u[0]);att=a.mean(1)[0];top=att.argsort(descending=True,stable=True)[:24]
        # Inspect accumulation and null perturbation with the same score scale.
        scores=t.stack([true,fake,gap,-gap,valid]);s=(scores-scores.mean(1,True))/scores.std(1,keepdim=True).clamp_min(1.e-7)
        sel=t.cat([top[:1],top[s[:3,top].argmax(1)],top[:5][s[2,top[:5]].argmax().view(1)],(att.log()+s[2:3]).argmax(1),(att.log()+s[1:2]).argmax(1)])
        mix=(a.log()+s[1:,None]).softmax(2);vec=self.message(self.pool(mix,u.expand(4,-1,-1)))
        return t.cat([f,p[sel],vec]),t.cat([diag.view(1),valid.mean().view(1),sel.float(),valid,att,weak_ink(rgb)])
def weak_ink(rgb):
    return ((255-rgb.float()).mean(2).reshape(7,32,7,32).mean((1,3))/255).flatten()
if __name__=='__main__': evaluate_model(Witness,'witness')
