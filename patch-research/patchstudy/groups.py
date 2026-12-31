from study import *
class Groups(Readouts):
    names=['FP','first','rim','uniform']+[t+str(k) for k in (6,12) for t in ['top','space','project','trace','inverse','sham','random','mean','projectavg','traceavg','tracerim','toprim']]
    def __init__(self,v):
        super().__init__(v)
        xy=t.tensor(np.indices((7,7)).reshape(2,-1).T,dtype=t.float32,device='cuda')
        self.rim=((xy-3).abs().amax(1)==3).float()/24
        self.spatial=t.exp(-.5*(xy[:,None]-xy[None,:]).square().sum(2))
        self.perm=t.randperm(49,generator=t.Generator().manual_seed(177)).cuda()
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('single sketch')
        x=self.begin(rgb[None]);
        for b in self.L[:10]:x=b(x)
        a,v=self.read(self.L[10](x));e,u=self.read(x);w=a[0].mean(0);z=self.pool(a,v);f=self.message(z);p=self.message(v[0]);first=p[w.argmax().view(1)]
        rim=self.rim@v[0];contrast=self.message(v[0]-rim); early=self.message(u[0]-self.rim@u[0]);g=contrast@contrast.T
        trace=g*(early@early.T);sp=self.spatial
        A=t.stack([sp,g,trace,trace,trace[self.perm][:,self.perm]])
        masks=t.zeros_like(A[:,0]);out=[f,first,self.message(z-rim),self.message(z-v.mean(1))];sel=[]
        j=t.arange(49,device=x.device);order=w.argsort(descending=True,stable=True);sign=w.new_ones((5,1));sign[3]=-1
        for k in range(1,13):
            var=A.diagonal(dim1=1,dim2=2).clamp_min(.0001)
            idx=(w*var.pow(sign)).masked_fill(masks.bool(),-1.).argmax(1)
            col=A.gather(2,idx[:,None,None].expand(-1,49,1)); A=A-col*col.transpose(1,2)/var.gather(1,idx[:,None])[:,:,None]
            masks=masks+(j==idx[:,None]).float()
            if k in (6,12):
                top=(order[:k,None]==j).any(0,keepdim=True).float();rand=(self.perm[:k,None]==j).any(0,keepdim=True).float()
                S=t.cat([top,masks,rand]);sel.append(S)
                W=S[:,None]*a;W=W/W.sum(-1,True).clamp_min(1e-12);y=self.pool(W,v.expand(7,-1,-1))
                out.extend([self.message(y),self.message(S[:4][::2]@v[0]/k),self.message(S[3:4]@v[0]/k),self.message(t.cat([y[3:4],y[:1]])-rim)])
        return t.cat(out),t.stack(sel)
if __name__=='__main__':evaluate_model(Groups,'groups')
