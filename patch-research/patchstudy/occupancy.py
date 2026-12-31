from study import *
class Occupancy(Readouts):
    names=['FP','first','rim','discount','common','repeat','exclusive','collide','discount_rim','repeat_rim','permuted','permuted_rim','square','root','square_rim','root_rim']
    def __init__(self,v):
        super().__init__(v)
        x,w=np.polynomial.legendre.leggauss(6)
        self.x=t.tensor((x+1)/2,device='cuda',dtype=t.float32)[:,None,None]
        self.w=t.tensor(w/2,device='cuda',dtype=t.float32)[:,None,None]
        i=t.arange(49,device='cuda');self.rim=(((i%7-3).abs()==3)|((i//7-3).abs()==3)).float()/24
        self.perm=t.randperm(49,generator=t.Generator().manual_seed(42)).cuda()
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('single sketch')
        a,v=self.read(self.stem(rgb[None]));A=a[0];first=self.message(v[0,A.mean(0).argmax().view(1)])
        # Conditional expected share per head when K other heads draw the same token.
        b=1-self.x*A;d=(self.w*b.prod(1,True)/b).sum(0);mass=1-(1-A).prod(0);total=A.sum(0)
        error=((A*d).sum(0)-mass).abs().max();c=1-A;unique=((c+1e-8).log().sum(0)-(c+1e-8).log()).exp()
        def norm(q):return q/q.sum(1,True).clamp_min(1.e-12)
        down=norm(A*d);up=norm(A*(1-d));sham=norm(A*d[:,self.perm]);r=self.rim;sq=norm(A*A);root=norm(A.sqrt())
        weights=t.stack([A,A-r,down,norm(A*mass/total.clamp_min(1e-12)),up,norm(A*unique),norm(A*(1-unique)),down-r,up-r,sham,sham-r,sq,root,sq-r,root-r])
        out=self.message(self.pool(weights,v.expand(len(weights),-1,-1)))
        return t.cat([out[:1],first,out[1:]]),t.stack([error,mass.sum()])
if __name__=='__main__':evaluate_model(Occupancy,'occupancy')
