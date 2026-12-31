from study import *
class Purify(Readouts):
    names=['FP','first','proj_cls','ink','no_bg','no_bg_mean','no_static','no_common','bg_cls','proj_bg','proj_cls_ink','cls_bg','under','over','reverse','sham','contrast','split']
    def __init__(self,v):
        super().__init__(v);self.z0=self.begin(t.full((1,224,224,3),255,dtype=t.uint8,device='cuda'));self.white=self.L[0].ln_1(self.z0)[1:,0];self.shuf=t.randperm(49,generator=t.Generator().manual_seed(42)).cuda()
        h=self.z0
        for b in self.L[:11]:h=b(h)
        self.static=self.fp(h)
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('single sketch')
        x=self.begin(rgb[None]);s=(self.L[0].ln_1(x[1:,0])-self.white).norm(dim=1);on=s>.05;on=on|~on.any();off=~on|on.all()
        for b in self.L[:11]:x=b(x)
        a,v=self.read(x);f=self.message(self.pool(a,v));p=self.message(v[0]);first=p[a.mean(1)[0].argmax().view(1)]
        masks=t.stack([on,off,off[self.shuf]]);w=a*masks[:,None];w=w/w.sum(2,True).clamp_min(1e-12)
        ink,bg,sham=self.message(self.pool(w,v.expand(len(w),-1,-1))).split(1)
        avg=self.message(v[0,off.new_ones(1).long()]*0+(v[0]*off[:,None]).sum(0,True));mu=self.message(v.mean(1))
        cls=unit((center(x[0])*self.v.ln_post.weight)@self.v.proj)
        def rm(z,h,c=1):return unit(z-c*(z*h).sum(-1,True)*h)
        def proj(z):return rm(z,cls)
        basis=unit(bg-self.static);d=rm(f,bg)
        results=[f,first,proj(f),ink,d,rm(f,avg),rm(f,self.static),rm(f,mu),proj(d),rm(proj(f),bg),proj(ink),rm(proj(f),proj(bg)),rm(f,bg,.5),rm(f,bg,1.5),rm(f,bg,-1),rm(f,sham),unit(f-self.static),rm(f,basis)]
        return t.cat(results),t.stack([(f*bg).sum(),(bg*cls).sum(),(bg*self.static).sum()])
if __name__=='__main__':evaluate_model(Purify,'purify')
