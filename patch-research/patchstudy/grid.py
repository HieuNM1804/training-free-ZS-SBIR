from multi import *
class Cross(Readouts):
    keys=['FP','rim','pre','mid','global','globalrim','midrim','earlyrim','decomp','vproj','corner']
    photos=['orig','early','mid','global','skip','val']
    names=['FP','first']+[i+'_'+j for j in photos for i in ['FP','rim','pre','mid','global','globalrim','midrim','earlyrim','decomp','vproj','corner']]
    def compare(self,v,G):
        return t.cat([v[:,:2]@G[0],(v[:,None,2:]@G).flatten(1,2)],1)
    def __init__(self,v):
        super().__init__(v);r=t.arange(7,device='cuda')-3;x,y=t.meshgrid(r,r,indexing='ij');self.w=t.stack([(x.abs()==3)|(y.abs()==3),(x.abs()==3)&(y.abs()==3)]).reshape(2,49).float();self.w/=self.w.sum(1,True)
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('one sketch')
        x=self.begin(rgb[None]);
        for b in self.L[:10]:x=b(x)
        a,v=self.read(self.L[10](x));e,u=self.read(x);z=self.pool(a,v);f=self.message(z);first=self.message(v[0,a.mean(1)[0].argmax().view(1)])
        def mixed(r):
            q=(e.log()+(a.log()-e.log())*r).softmax(2);w=u+(v-u)*r.transpose(1,2);return self.message(self.pool(q,w)),self.message(self.w[:1]@w[0])
        t0=1-(unit(u.view(49,12,64))*unit(v.view(49,12,64))).sum(2).mean(1);r=1-t.sigmoid(2*(t0-t0.mean())/t0.std().clamp_min(1.e-6));global_,br=mixed(r.view(1,1,49));mid,bm=mixed(t.full_like(r,.5).view(1,1,49));pre=self.message(self.pool(e,u));nb=self.w@v[0];b,c=self.message(nb).split(1);rm=lambda z,r:unit(z-(z*r).sum(1,True)*r)
        return t.cat([f,first,f,rm(f,b),pre,mid,global_,rm(global_,br),rm(mid,bm),rm(pre,self.message(self.w[:1]@u[0])),self.message(z-nb[:1]),self.message(rm(z,unit(nb[:1]))),rm(f,c)]),t.stack([(f*b).sum(),(global_*br).sum()])
if __name__=='__main__':evaluate_model(Cross,'grid')

