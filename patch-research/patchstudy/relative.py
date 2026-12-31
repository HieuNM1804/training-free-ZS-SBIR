from study import *
class Relative(Readouts):
    names=['FP','first']+[d+'_'+r for d in ['end','mix'] for r in ['no','rim','all','shuffled','other','cross','cross_inv','inhibit','keynull','strata','adaptive','mirror','contrast','center']]
    def __init__(self,v):
        super().__init__(v);r=t.arange(7,device='cuda')-3;x,y=t.meshgrid(r,r,indexing='ij');rim=((x.abs()==3)|(y.abs()==3)).flatten().float()/24
        self.rim=rim[None,:].expand(12,-1);self.shuf=self.rim[:,t.randperm(49,generator=t.Generator().manual_seed(42)).cuda()];self.uniform=t.ones_like(self.rim)/49
    def contrasts(self,a,v):
        w=a[0];V=v.view(49,12,64).transpose(0,1);l=w.log();h=(w.sum(0,True)-w)/11
        centered=l-l.mean(1,True);anti=(-l).softmax(1)
        # Find keys ranked as typical rather than high or low, using other heads only.
        t0=(l-l.median(1,True).values).abs()/l.std(1,keepdim=True).clamp_min(1e-6);t1=(t0.sum(0,True)-t0)/11
        den=lambda x:x/x.sum(1,True).clamp_min(1e-8)
        # Separate global key and head-specific preferences in the estimator of a reference patch.
        typical=(-t1).softmax(1);reliable=den(self.rim*typical);cross=den(self.rim*h);neg=den(self.rim/(h+1e-8));r=self.rim
        weights=t.stack([w,w-r,w-self.uniform,w-self.shuf,w-h,w-cross,w-neg,w-anti,w-typical,w-reliable,w-den(typical/(h+1e-8)),w-den(r*anti),w-den(r*w),w-den(1-24*r)])
        return self.message((weights.unsqueeze(2)@V).reshape(len(weights),768))
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('single sketch')
        x=self.begin(rgb[None]);
        for b in self.L[:10]:x=b(x)
        a,v=self.read(self.L[10](x));e,u=self.read(x);first=self.message(v[0,a.mean(1)[0].argmax().view(1)])
        out=self.contrasts(a,v);early=self.contrasts(((e.log()+a.log())*.5).softmax(2),(u+v)*.5)
        return t.cat([out[:1],first,out,early]),(a@self.rim[0]).flatten()
if __name__=='__main__':evaluate_model(Relative,'relative')
