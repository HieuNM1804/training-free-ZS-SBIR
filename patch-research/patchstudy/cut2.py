from study import *
class Cut(Readouts):
    # Rank 2 is the nearest alternative in attention. Source cannot write into CLS either.
    names=['FP','first','closest24','stable','stable_control','relative','reverse','agree','pooled','control_pool','reverse_pool','drop_first','drop_control','ranked','ranked_reverse']
    def __init__(self,m):
        super().__init__(m);self.seq=t.arange(50,device='cuda')
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('single sketch')
        x=self.begin(rgb[None]);
        for b in self.L[:9]: x=b(x)
        orig=self.L[10](self.L[9](x));a,v=self.read(orig);f=self.message(self.pool(a,v));p=self.message(v[0]);prior=a.mean(1)[0]
        top=prior.argsort(descending=True,stable=True)[:24];m=self.seq[None,:]!=(top[:2,None]+1)
        h=x.expand(-1,2,-1).contiguous()
        for b in self.L[9:11]:h=self.step(b,h,m[:,None,None,:])
        w,u=self.read(h);edited=self.message(u);drop=self.message(self.pool(unit_sum(w*m[:,None,1:]),u))
        tangent=lambda z:unit(z-(z*f).sum(-1,True)*f)
        drift=(tangent(p)[None]-tangent(edited)).norm(dim=-1);effect=(drift[1]-drift[0])/(drift.sum(0)+1.e-6)
        c=top[2:];s=effect[c];closest=(p[c]*f).sum(-1);k=s.argmax();r=s.argmin()
        ix=t.cat([top[:1],c.index_select(0,t.stack([closest.argmax(),drift[0,c].argmin(),drift[1,c].argmin(),k,r]))])
        gate=t.where(ix[2]==ix[4],p.index_select(0,ix[4:5]),f)
        vals=t.stack([-drift[0],-drift[1],effect]);vals=(vals-vals.mean(1,True))/vals.std(1,keepdim=True).clamp_min(1e-6)
        weights=unit_sum(a*t.stack([vals[2],vals[1],-vals[2]])[:,None].exp());pooled=self.message(self.pool(weights,v.expand(3,-1,-1)))
        rank=t.stack([1+s,1-s])*prior[c];ri=c[rank.argmax(1)]
        out=t.cat([f,p.index_select(0,ix),gate,pooled,drop,p.index_select(0,ri)])
        return out,t.cat([ix,ri,drift.flatten(),effect])
def unit_sum(x):return x/x.sum(-1,True).clamp_min(1e-12)
if __name__=='__main__':evaluate_model(Cut,'cut2')

