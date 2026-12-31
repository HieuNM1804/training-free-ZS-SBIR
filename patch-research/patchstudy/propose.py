from study import *
class Propose(Readouts):
    names=['FP','first','each_top','mutual','unique','above_avg']+[name+str(i) for name in ('r','h','p','s','u') for i in range(12)]
    def __init__(self,v):
        super().__init__(v)
        self.eye=t.eye(12,device='cuda')[:,:,None]
        self.perm=t.randperm(49,generator=t.Generator().manual_seed(42)).cuda()
        g=t.arange(7,device='cuda')-3;x,y=t.meshgrid(g,g,indexing='ij');self.edge=(((x.abs()==3)|(y.abs()==3)).flatten().float()/24)
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('single sketch')
        a,v=self.read(self.stem(rgb[None]));w=a[0];v=v[0];z=self.pool(a,v[None]);f=self.message(z)
        ranks=w.mean(0).argsort(descending=True,stable=True)[:12];top=w.argmax(1);r=self.message(v[ranks]);p=self.message(v[top])
        # Independent heads gather their own best patch. Match a peak against the consensus of the other 11 heads.
        H=v.view(49,12,64).transpose(0,1);x=H.gather(1,top[:,None,None].expand(12,1,64))
        S=z.view(12,64);mean=(H*self.edge[None,:,None]).sum(1);q=(w.sum(0,True)-w)/11
        def gather(b):return (b[:,None,:]@H).reshape(1,768)
        def norm(b):return b/b.sum(1,True).clamp_min(1e-9)
        read=t.cat([x.reshape(1,-1),gather(norm((w*q).sqrt())),gather(norm(w/(q+1e-5))),gather(norm((w-q).clamp_min(0)))])
        # h uses one head as proposer for the complete descriptor, s changes a single head, u subtracts one reference at a time.
        single=(S+self.eye*(x[:,0]-S)).reshape(12,768);sub=(S-self.eye*mean).reshape(12,768)
        return t.cat([f,r[:1],self.message(read),r,self.message(w@v),p,self.message(single),self.message(sub)]),t.cat([top,ranks])
if __name__=='__main__':evaluate_model(Propose,'propose')
