from study import *
class Anti(Readouts):
    names=['FP','first','rim','all','closest','farthest','minatt','typical','refined']+[f'neg{i}' for i in range(49)]+[f'pos{i}' for i in range(49)]
    def __init__(self,v):
        super().__init__(v)
        i=t.arange(49,device='cuda');self.rim=(((i%7-3).abs()==3)|((i//7-3).abs()==3)).float()/24
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('single sketch')
        a,val=self.read(self.stem(rgb[None]));v=val[0];z=self.pool(a,val);f=self.message(z);p=self.message(v);w=a[0].mean(0);first=p[w.argmax().view(1)]
        rim=self.rim@v;b=self.message(rim[None]);neg=self.message(z-v);sim=(p*f).sum(1);score=(p*b).sum(1)
        ids=t.stack([sim.argmax(),sim.argmin(),w.argmin(),score.argmax()]);n=self.message(z-rim)
        mode=self.message(z-(self.rim*score.clamp_min(0)).unsqueeze(0)@v/(self.rim@score.clamp_min(0)).clamp_min(1e-5))
        return t.cat([f,first,n,self.message(z-v.mean(0)),neg[ids],mode,neg,p]),t.cat([sim,score,w])
if __name__=='__main__':evaluate_model(Anti,'anti')
