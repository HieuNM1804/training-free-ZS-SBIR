from study import *
class Border(Readouts):
    names=['FP','first','rim','middle','inside','corners','sides','rows','cols','shuffled','rotated','v_rim','v_shuffled','center','centered','ring_soft','balanced','near','split_sides','headwise','preproj_rim','preproj_in','reflect','tilt']
    def __init__(self,v):
        super().__init__(v);a=t.arange(7,device='cuda')-3;x,y=t.meshgrid(a,a,indexing='ij');r=t.stack([x.abs(),y.abs()]).amax(0);rim=(r==3);shuf=t.randperm(49,generator=t.Generator().manual_seed(42)).cuda();self.masks=t.stack([rim,r==2,~rim,(x.abs()==3)&(y.abs()==3),rim&(x.abs()!=y.abs()),x.abs()==3,y.abs()==3,rim.flatten()[shuf].view(7,7),rim.roll([3,3],(0,1)),r==0,x*x+y*y,(r==2)|(r==3),x==3,x==-3,y==3,y==-3]).reshape(-1,49).float();self.masks/=self.masks.sum(1,True)
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('single sketch')
        x=self.stem(rgb[None]);a,v=self.read(x);z=self.pool(a,v);f=self.message(z);first=self.message(v[0,a.mean(1)[0].argmax().view(1)])
        avg=self.masks@v[0];m=self.message(avg);rm=lambda z,r,c=1.:unit(z-c*(z*r).sum(-1,True)*r);n=m[:1];q=unit(avg[:1].view(12,64));h=z.view(12,64)
        return t.cat([f,first,rm(f,m[:9]),self.message(rm(z,unit(avg[[0,7]]))),rm(f,m[9:10]),unit(f-n),rm(f,m[10:11]),unit(self.message(z)-n*(z.norm()/avg[0].norm())),rm(f,m[11:12]),unit(rm(f,m[12:]).mean(0,True)),self.message((h-(h*q).sum(1,True)*q).reshape(1,-1)),self.message(z-avg[:1]),self.message(z-avg[2:3]),rm(f,n,2.),rm(f,n,1.25)]),t.stack([(f*n).sum(),(m[2]*n).sum()])
if __name__=='__main__':evaluate_model(Border,'border')
