from study import *
class Pair(Readouts):
    names=['FP','first','rim','remove','amplify','rim_remove','rim_amplify','rand_remove','rand_amplify','rand_rim_remove','rand_rim_amplify']
    def __init__(self,v):
        super().__init__(v)
        xy=np.indices((7,7)).reshape(2,-1).T
        D=abs(xy[:,None]-xy[None,:]).max(2);near=(D==1);perm=np.random.default_rng(42);rand=near.copy()
        for i,row in enumerate(rand):
            ok=D[i]>0;row[ok]=perm.permutation(row[ok])
        assert (near.sum(1)==rand.sum(1)).all() and not np.diag(rand).any()
        self.groups=t.tensor(np.stack([near,(D>1),rand,(D>0)&~rand]),device='cuda',dtype=t.float32)
        self.rim=t.tensor(abs(xy-3).max(1)==3,device='cuda',dtype=t.float32)/24
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('one sketch')
        x=self.begin(rgb[None]);
        for block in self.L[:10]:x=block(x)
        b=self.L[10];m=b.attn;h=b.ln_1(x)
        Q,K,V=F.linear(h[:,0],m.in_proj_weight,m.in_proj_bias).reshape(50,3,12,64).permute(1,2,0,3).unbind()
        w=((Q[:,1:]@K.transpose(1,2))/8).softmax(-1)[:,:,1:]
        writes=((w*self.groups[:,None])@V[:,1:]).transpose(1,2).reshape(4,49,768)
        d=F.linear(writes,m.out_proj.weight);r=(x+b.attention(h))[1:].transpose(0,1)
        z=t.cat([r,r-d,r-d[::2]-d[1::2]])
        y=b.mlp(b.ln_2(z));original=r+y[:1];I=y[:1]-y[1:5:2]-y[2:5:2]+y[5:]
        H=t.cat([original,original-I[:1],original+I[:1],original-I[1:],original+I[1:]])
        a,v=self.read(F.pad(H,(0,0,1,0)).transpose(0,1));u=self.pool(a,v);f=self.message(u);c=self.message(u-self.rim@v);first=self.message(v[0,a[0].mean(0).argmax().view(1)])
        return t.cat([f[:1],first,c[:1],f[1:3],c[1:3],f[3:],c[3:]]),I.norm(dim=-1).mean(1)
if __name__=='__main__':evaluate_model(Pair,'pair')
