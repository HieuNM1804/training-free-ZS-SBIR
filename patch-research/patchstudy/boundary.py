from reference import *
class Boundary(Reference):
    names=['FP','first','photo','rim','harmonic','mirror','permuted','self_free','tangent','opposite']+['seed'+str(i) for i in range(42,54)]
    def __init__(self,v):
        super().__init__(v)
        x=np.indices((7,7)).reshape(2,49).T;offset=x[:,None]-x[None,:];adj=(abs(offset).sum(2)==1).astype(float);A=adj/adj.sum(1,keepdims=True)
        edge=(abs(x-3).max(1)==3);Q=A*(~edge)[:,None];H=np.linalg.solve(np.eye(49)-Q,np.diag(edge.astype(float)))
        assert np.allclose(H.sum(1),1) and np.allclose(H@x,x) and np.allclose(H[:,~edge],0)
        perm=np.arange(49);perm[edge]=np.random.default_rng(42).permutation(perm[edge]);B=H.copy();B[edge]=(A@H)[edge];B[edge,edge]=0;B/=B.sum(1,keepdims=True)
        self.rules=t.tensor(np.stack([H,H[:,::-1],H[:,perm],B,0.5*(H+H[:,::-1]),2*edge[None,:]/24.-H]),device='cuda',dtype=t.float32)
        self.random=t.stack([self.weights[0,t.randperm(49,generator=t.Generator().manual_seed(i)).cuda()] for i in range(42,54)])
        assert t.equal(self.random[0],self.weights[1])
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('single sketch')
        h=self.begin(rgb[None])
        for block in self.L[:10]:h=block(h)
        a,v=self.read(self.L[10](h));e,u=self.read(h);f=self.message(self.pool(a,v));first=self.message(v[0,a.mean(1)[0].argmax().view(1)])
        w=((a.log()+e.log())*.5).softmax(2);V=(v+u)*.5;z=self.pool(w,V)
        contrast=self.pool(w-w@self.rules,V.expand(6,-1,-1));return t.cat([f,first,self.message(z),self.message(z-self.weights[:1]@V[0]),self.message(contrast),self.message(z-self.random@V[0])]),contrast.norm(dim=1)
    @staticmethod
    def index(split):
        j=split[-1];p=Path('depth'+j+'.npy');assert hashlib.sha256(p.read_bytes()).hexdigest() in Path('depth.log').read_text()
        return t.tensor(np.load(p)[[0,0]+[2]*20],device='cuda').contiguous()
