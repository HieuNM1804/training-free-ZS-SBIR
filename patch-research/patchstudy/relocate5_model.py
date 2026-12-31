"""Ten unordered swaps on one sketch, with top five positions fixed before any swap."""
import torch as t

def blocks(rgb):
    return rgb.view(7,32,7,32,3).permute(0,2,1,3,4).reshape(49,32,32,3)

def reorder(x,ij,grid):
    i,j=ij[:,:,None].unbind(1)
    return x[t.where(grid==i,j,t.where(grid==j,i,grid))].view(10,7,7,32,32,3).transpose(2,3).reshape(10,224,224,3)

def build(parent,model):
    class Relocate(parent):
        def __init__(self,model):
            super().__init__(model)
            self.ij=t.triu_indices(5,5,offset=1,device='cuda').T.contiguous()
            self.grid=t.arange(49,device='cuda')[None]
            self.batch=t.arange(10,device='cuda')[:,None]
            self.incidence=t.nn.functional.one_hot(self.ij,5).reshape(20,5).float().T.contiguous()/4

        def one(self,rgb):
            if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('single RGB sketch')
            a,z=self.read(self.stem(rgb[None]));f=self.message(self.pool(a,z))
            a0=a.mean(1)[0];ids=a0.argsort(stable=True,descending=True)[:5]
            orig=self.message(z[0,ids]);cells=blocks(rgb);ij=ids[self.ij]
            a1,z1=self.read(self.stem(reorder(cells,ij,self.grid)))
            f1=self.message(self.pool(a1,z1));after=self.message(z1[self.batch,ij])
            old=orig[self.ij]
            def sim(v):return self.incidence@((old*v).sum(-1).flatten())
            ink=(255-cells[ids].float()).mean((1,2,3))/255
            x=t.stack([ids.float(),a0[ids],(orig*f).sum(-1),ink,sim(after),sim(after.flip(1))],1)
            return t.cat([f,orig,f1,after.reshape(20,512)]),x
    return Relocate(model)
