from study import *
class Context(Readouts):
    names=['FP','first','rim','matched','shuffled','mean','self','inner','relative']
    def __init__(self,v):
        super().__init__(v)
        self.start=v.ln_pre(v.positional_embedding[1:])[:,None,:].expand(-1,2,-1)
        k=t.arange(49,device='cuda');self.rim=(((k%7-3).abs()==3)|((k//7-3).abs()==3)).float()/24
        self.perm=t.randperm(49,generator=t.Generator().manual_seed(42)).cuda()
        mask=F.pad(~t.eye(49,device='cuda',dtype=t.bool),(1,0),value=True)
        self.mask=t.stack([mask,t.ones_like(mask)])[:,None]
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('single sketch')
        h=self.begin(rgb[None]);r=self.start
        for b in self.L[:11]:
            m=b.attn;u=b.ln_1(h);x=b.ln_1(r);head=lambda a:a.permute(1,0,2).reshape(a.size(1),len(a),12,64).transpose(1,2)
            q=head(F.linear(x,m.in_proj_weight[:768],m.in_proj_bias[:768]));k,v=map(head,F.linear(u,m.in_proj_weight[768:],m.in_proj_bias[768:]).chunk(2,-1))
            y=F.scaled_dot_product_attention(q,k.expand_as(k.expand(2,-1,-1,-1)),v.expand(2,-1,-1,-1),attn_mask=self.mask)
            r=r+m.out_proj(y.transpose(1,2).reshape(2,49,768)).transpose(0,1);r=r+b.mlp(b.ln_2(r));h=b(h)
        a,v=self.read(h);z=self.pool(a,v);first=self.message(v[0,a.mean(1)[0].argmax().view(1)])
        c=F.linear(self.L[11].ln_1(r).transpose(0,1),self.wv);p=c[:1];d=self.pool(a,p)
        base=t.cat([self.rim[None]@v[0],d,self.pool(a,p[:,self.perm]),p.mean(1),self.pool(a,c[1:]),self.rim[None]@p[0],d-p.mean(1)+self.rim[None]@v[0]])
        return t.cat([self.message(z),first,self.message(z-base)]),base.norm(dim=1)
if __name__=='__main__':evaluate_model(Context,'context')
