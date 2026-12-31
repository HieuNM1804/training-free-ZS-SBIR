"""Translations and stroke transport on a 7 by 7 ViT-B/32 lattice."""
import torch as t
import torch.nn.functional as F

OFFSETS=((-16,0),(0,-16),(16,16))

def views(rgb):
    w=F.pad(rgb,(0,0,16,16,16,16),value=255)
    return t.stack([rgb]+[w[16-y:240-y,16-x:240-x] for y,x in OFFSETS])

class Geometry:
    def __init__(self,device):
        i=t.arange(196); y,x=i//14,i%14
        def mask(dy,dx):
            a,b=y+dy//16,x+dx//16
            keep=(a>=0)&(a<14)&(b>=0)&(b<14)
            dest=(a//2)*7+b//2
            return (F.one_hot(dest.clamp(0,48),49)*keep[:,None]).float().to(device)
        self.src=mask(0,0).T.contiguous()
        self.dest=t.stack([mask(*d) for d in OFFSETS])
        j=t.arange(49,device=device)
        r=((j//7-3)**2+(j%7-3)**2).float().sqrt()
        self.dr=(r[:,None]-r).abs()

    def transport(self,rgb):
        ink=(255-rgb.float()).mean(2).reshape(14,16,14,16).mean((1,3)).flatten()/255
        s=self.src*ink[None]*0.25
        w=s@self.dest
        return s.sum(-1),w

    def measure(self,rgb,f,p):
        ink,w=self.transport(rgb)
        weight=w.sum(-1)
        valid=(ink>=.001)&(weight>0).all(0)
        mask=(w>0).float()
        disjoint=((mask@mask.transpose(1,2))==0).all(0)
        l=ink.clamp_min(1.e-15).log2();dl=(l[:,None]-l).abs()
        ok=valid[:,None]&valid&disjoint&(self.dr<=.5)&(dl<=1.)
        other=dl.masked_fill(~ok,t.inf).argmin(1)
        matched=ok.any(1)
        c=(p*f[:,None,:]).sum(-1)
        resid=F.normalize(p-c[:,:,None]*f[:,None,:],dim=-1)
        sim=resid[0]@resid[1:].transpose(1,2)
        dest=w/weight[:,:,None].clamp_min(1.e-15)
        true=(sim*dest).sum(2).mean(0)
        wrong=(sim*dest.index_select(1,other)).sum(2).mean(0)
        ids=c[0].argsort(descending=True,stable=True)[:12]
        info=t.stack([ids.float(),c[0,ids],true[ids],wrong[ids],valid[ids].float(),
                      matched[ids].float(),other[ids].float(),ink[ids],ink[other[ids]],
                      self.dr[ids,other[ids]]],1)
        return ids,info
