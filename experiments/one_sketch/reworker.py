from . import worker as base
from .worker import t,sys,json
class Probe(base.Index):
    def __init__(self,*args):
        self.samples=[]
        super().__init__(*args)
        self.probe=True
    def encode(self,x):
        if len(x)==64 and len(self.samples)<3:self.samples.append(x.clone())
        return super().encode(x)
    def scores(self,x):
        all_scores=super().scores(x)
        if not self.probe or t.all(x==1):return all_scores
        self.probe=False
        features,photo=self.features,self.photo
        pixels=t.cat(self.samples);obs=[]
        for n in (128,64,192):
            ids=t.randperm(n);self.features=t.cat([self.encode(z) for z in pixels[ids].split(64)])
            self.photo=[(100*(self.features@bank.T)).softmax(-1) for bank in self.banks[4:]]
            got=super().scores(x)[:,ids.argsort()];ref=all_scores[:,:n]
            delta=(got-ref).abs().amax(1)
            bad=(((ref[:,:,None]-ref[:,None,:])>2e-6)&(got[:,:,None]<got[:,None,:])).sum((1,2))
            obs.append([n,delta.tolist(),bad.tolist()]);assert delta.max()<=1e-6 and not bad.any()
        self.features,self.photo=features,photo
        print('gallery',json.dumps(obs),file=sys.stderr,flush=True)
        return all_scores
base.Index=Probe
if __name__=='__main__':base.main()
