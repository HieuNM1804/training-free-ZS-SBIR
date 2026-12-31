from study import *
class NullPatch(Readouts):
    names=['FP','first','null','static','active','random','pre_null','preout','early','early_null','mid','mid_null','ink_null','head_null','suppress','plane','plane2','flip','edge','pure','robust']
    def __init__(self,v):
        super().__init__(v);white=self.begin(t.full((1,224,224,3),255,dtype=t.uint8,device='cuda'));self.zero=self.L[0].ln_1(white)[1:,0];self.shuf=t.randperm(49,generator=t.Generator().manual_seed(42)).cuda()
        for b in self.L[:11]:white=b(white)
        self.static=self.message(self.read(white)[1].mean(1));self.rim=(v.positional_embedding.new_ones(7,7));self.rim[1:6,1:6]=0
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('single sketch')
        x=self.begin(rgb[None]);s=(self.L[0].ln_1(x[1:,0])-self.zero).norm(dim=1);on=s>.05;on=on|~on.any();off=~on;bg=off|on.all();avg=lambda z,m:(z*m[:,None]).sum(1)/m.sum().clamp_min(1)
        for b in self.L[:10]:x=b(x)
        u,y=self.read(x);a,v=self.read(self.L[10](x));z=self.pool(a,v);f=self.message(z);first=self.message(v[0,a.mean(1)[0].argmax().view(1)])
        nb=avg(v,bg);n=self.message(nb);e=self.message(avg(y,bg));g=self.message(self.pool(u,y));h=self.message(self.pool((a*u).sqrt()/(a*u).sqrt().sum(2,True),.5*(v+y)))
        def rm(z,r,c=1.):return unit(z-c*(z*r).sum(-1,True)*r)
        w=a*on;i=self.message(self.pool(w/w.sum(2,True),v));q=unit(nb.reshape(12,64));b=z.view(12,64);head=self.message((b-(b*q).sum(1,True)*q).reshape(1,-1));p=rm(f,n);q0=rm(f,self.static)
        r=self.message(avg(v,t.where(off.any(),off,on)*((unit(v[0])*unit(nb)).sum(1).clamp_min(0)**2)))
        return t.cat([f,first,p,q0,rm(f,self.message(avg(v,on))),rm(f,self.message(avg(v,bg[self.shuf]))),rm(f,e),self.message(rm(z,unit(nb))),g,rm(g,e),h,rm(h,self.message(nb+avg(y,bg))),rm(i,n),head,rm(f,n,.5),rm(p,rm(e,n)),rm(p,rm(self.static,n)),rm(f,n,-1),rm(f,self.message(avg(v,self.rim.flatten()))),t.where(off.any(),p,f),rm(f,r)]),t.stack([off.sum(),(n*f).sum(),(n*self.static).sum()])
if __name__=='__main__':evaluate_model(NullPatch,'nullguard')

