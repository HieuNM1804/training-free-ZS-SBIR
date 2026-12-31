from reference import *
class Matched(Reference):
    names=['FP','first','photo','sketch','both','shuffled','shifted','uniform','distance','rim_11','mid10','mid11']
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('single sketch')
        x=self.begin(rgb[None]);
        for b in self.L[:10]:x=b(x)
        a,v=self.read(self.L[10](x));e,u=self.read(x);z=self.pool(a,v);f=self.message(z);first=self.message(v[0,a.mean(1)[0].argmax().view(1)])
        avg=(u+v)*.5;h=self.pool(((e.log()+a.log())*.5).softmax(2),avg);raw=self.message(h);ref=self.weights@avg[0]
        return t.cat([f,first,raw,self.message(h-ref[:1]),self.message(h-ref),self.message(z-self.weights[:1]@v[0]),self.message(h-self.weights[:1]@u[0]),self.message(h-self.weights[:1]@v[0])]),t.stack([z.norm(),ref[0].norm()])
    @staticmethod
    def index(split):
        j=split[-1];p=Path('depth'+j+'.npy');assert hashlib.sha256(p.read_bytes()).hexdigest() in Path('depth.log').read_text()
        return t.tensor(np.load(p)[[0,0,2,0,2,2,2,2,2,2,2,2]],device='cuda').contiguous()
