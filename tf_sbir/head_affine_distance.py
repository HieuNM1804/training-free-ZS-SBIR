"""Expected-normalized point-to-affine-space distances using separate image feature maps."""

import torch


class Reference:
    def __init__(self, anchors):
        a=anchors.double()
        self.mean=a.mean(0).float()
        centered=a-a.mean(0)
        cov=torch.einsum("nhd,nhe->hde",centered,centered)/len(a)
        self.scale=cov.diagonal(dim1=1,dim2=2).sum(1).sqrt().float()
        self.cov=(cov/self.scale.double().square()[:,None,None]).float()
        d=anchors.shape[2]
        self.ix=torch.triu_indices(d,d,device=a.device)
        self.factor=torch.where(self.ix[0]==self.ix[1],1.,2.)
        self.eye=torch.eye(d,device=a.device)

    def center(self,t):
        return (t-self.mean)/self.scale[None,:,None]

    def point(self,t):
        v=self.center(t)
        quadratic=v[:,:,self.ix[0]]*v[:,:,self.ix[1]]
        return torch.cat((quadratic,v),2).flatten(1)

    def matrix(self,upper,kind):
        n,h,_=upper.shape
        d=len(self.eye)
        if kind=="point":
            return self.eye.expand(n,h,d,d)
        mat=torch.empty((n,h,d,d),device=upper.device,dtype=torch.float32)
        u=upper.float()
        mat[:,:,self.ix[0],self.ix[1]]=u
        mat[:,:,self.ix[1],self.ix[0]]=u
        if kind=="outside":return mat
        if kind=="inside":return self.eye-mat
        if kind=="wrong":return mat.roll((17,17),(2,3))
        raise ValueError(kind)

    def coefficients(self,t,upper,kind):
        m=self.matrix(upper,kind)
        v=self.center(t)
        projected=(m @ v.unsqueeze(3)).squeeze(3)
        bias=(v*projected).sum(2)
        # Exactly average the squared residual over the fixed, unlabeled anchor photos.
        normalizer=(m*self.cov).sum((2,3))+bias
        assert normalizer.min()>1e-6
        weighted=1/(t.shape[1]*normalizer)
        quadratic=m[:,:,self.ix[0],self.ix[1]]*self.factor
        coefficients=torch.cat((quadratic,-2*projected),2)*weighted[:,:,None]
        return coefficients.flatten(1), (bias*weighted).sum(1)

    def direct(self,t,upper,points,kind):
        m=self.matrix(upper,kind)
        v,x=self.center(t),self.center(points)
        bias=torch.einsum("bhd,bhde,bhe->bh",v,m,v)
        denom=(m*self.cov).sum((2,3))+bias
        delta=x[None]-v[:,None]
        return (torch.einsum("bghd,bhde,bghe->bgh",delta,m,delta)/denom[:,None]).mean(2)


def cosine_scale(distance):
    distance=distance.clamp_min(0)
    return (1-distance)/(1+distance)
