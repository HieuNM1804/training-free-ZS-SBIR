from study import *
class Reference(Readouts):
    names=['FP','first','photo','sketch','both','shuffled','shifted','uniform','mid_sketch','mid_both','distance']
    def __init__(self,v):
        super().__init__(v)
        r=t.arange(7,device='cuda')-3
        x,y=t.meshgrid(r,r,indexing='ij');outer=(x.abs()==3)|(y.abs()==3)
        shuffled=outer.flatten()[t.randperm(49,generator=t.Generator().manual_seed(42)).cuda()].view(7,7)
        masks=t.stack([outer,shuffled,outer.roll([3,3],(0,1)),t.ones_like(outer),x*x+y*y]).reshape(-1,49).float()
        self.weights=masks/masks.sum(1,True)
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('one RGB sketch')
        x=self.begin(rgb[None]);
        for b in self.L[:10]:x=b(x)
        a,v=self.read(self.L[10](x));e,u=self.read(x);z=self.pool(a,v);f=self.message(z);first=self.message(v[0,a.mean(1)[0].argmax().view(1)])
        d=self.message(z-self.weights@v[0]);avg=(u+v)*0.5
        h=self.pool(((e.log()+a.log())*0.5).softmax(2),avg)
        mid=self.message(h-self.weights[:1]@avg[0]);return t.cat([f,first,f,d[:1],d[:4],mid,mid,d[4:]]),t.stack([z.norm(),(self.weights[:1]@v[0]).norm()])
    @staticmethod
    def index(split):
        j=split[-1];p=Path('depth'+j+'.npy');assert hashlib.sha256(p.read_bytes()).hexdigest() in Path('depth.log').read_text()
        return t.tensor(np.load(p)[[0,0,2,0,2,2,2,2,0,2,2]],device='cuda').contiguous()

def retrieve_one(sketch_rgb,index,frozen_config):
    v,_=frozen_config.one(sketch_rgb)
    return (v.unsqueeze(1)@index).squeeze(1)
