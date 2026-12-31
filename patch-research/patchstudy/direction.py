from study import *
class Direction(Readouts):
    names=['FP','first','active_read','empty_read','active_pick','quiet_pass','no_white','no_ink','reverse_pass','sham_pass','late_pass','early_pass','quiet_read','quiet_first']
    def __init__(self,v):
        super().__init__(v);self.idx=t.arange(50,device='cuda');self.white=self.L[0].ln_1(self.begin(t.full((1,224,224,3),255,dtype=t.uint8,device='cuda'))[1:,0]);self.shuf=t.randperm(49,generator=t.Generator().manual_seed(42)).cuda()
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('single sketch')
        x=self.begin(rgb[None]);s=(self.L[0].ln_1(x[1:,0])-self.white).norm(dim=1);on=s>.05;on=on|~on.any();off=~on|on.all();a0=F.pad(on,(1,0),value=True);e0=~a0;A=~(a0[:,None]&e0[None]);E=~(e0[:,None]&a0[None]);o=t.ones_like(A);reversed=F.pad(on[self.shuf],(1,0),value=True);sham=~(reversed[:,None]&~reversed[None]);other=~a0;other=other|(self.idx==0)
        masks=[t.stack([o,A,o&a0,o&other,E,sham,A if i else o,o if i else A])[:,None] for i in (0,1)]
        z=x.expand(-1,8,-1).contiguous()
        for i,b in enumerate(self.L[:11]):z=self.step(b,z,masks[int(i>=6)])
        w,v=self.read(z);orig=self.message(self.pool(w,v));p=self.message(v[0]);pr=w[0].mean(0);first=p[pr.argmax().view(1)];k=p[(pr*on).argmax().view(1)]
        def read(j,m):
            att=w[j]*m;return self.message(self.pool((att/att.sum(1,True).clamp_min(1e-20))[None],v[j:j+1]))
        return t.cat([orig[:1],first,read(0,on),read(0,off),k,orig[1:],read(1,on),self.message(v[1,w[1].mean(0).argmax().view(1)])]),t.stack([on.float().sum(),(pr*on).sum()])
if __name__=='__main__':evaluate_model(Direction,'direction')
