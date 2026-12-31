"""Label-free sketch patch selection. FP token 0, then 49 patch vectors."""
import torch as t
from torch.nn.functional import normalize

class Index:
    def __init__(self,photos):
        self.G=photos
        self.mu=photos.mean(0)
        self.X=photos-self.mu
        self.H=normalize(self.X,dim=1)
        self.cov=self.X.T@self.X/(len(self.X)-1)

    def choose(self,x,k=200):
        f,p=x[:,0],x[:,1:]
        near=(p*f[:,None]).sum(-1).argsort(dim=1,descending=True,stable=True)[:,:12]
        seed=((f-self.mu)@self.G.T).topk(k,1).indices
        u=self.H[seed].mean(1)
        ref=(u@self.H.T).topk(k*2,1).indices
        sd=((p@self.cov)*p).sum(-1).clamp_min(1e-12).sqrt()
        scores=(p*self.X[ref].mean(1)[:,None]).sum(-1)/sd
        chosen=near.gather(1,scores.gather(1,near).argmax(1,True))[:,0]+1
        return chosen,u

    @t.inference_mode()
    def retrieve_one(self,model,rgb):
        if tuple(rgb.shape)!=(224,224,3) or rgb.dtype!=t.uint8:
            raise ValueError('one RGB sketch required')
        tokens,_=model.one(rgb)
        choice,_=self.choose(tokens[None])
        return int(choice[0])-1,tokens[choice[0]]@self.G.T
