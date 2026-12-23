"""AdaIN-style hidden-token moment transfer; frozen-model prior-art control."""
import torch

class HiddenMoments:
    def __init__(self,model,layers=(0,3,6,9)):
        self.layers=layers;self.mode='collect';self.site=None
        self.sums={i:[0,0,0] for i in layers};self.targets={};self.hooks=[]
        for i in layers:self.hooks.append(model.visual.transformer.resblocks[i].register_forward_hook(self.hook(i)))

    def hook(self,index):
        def run(module,args,output):
            if self.mode=='native':return output
            values=output.float()
            mean=values[1:].mean(0,keepdim=True)
            std=values[1:].var(0,unbiased=False,keepdim=True).clamp_min(1e-8).sqrt()
            if self.mode=='collect':
                self.sums[index][0]+=mean.sum(1,keepdim=True)
                self.sums[index][1]+=std.sum(1,keepdim=True)
                self.sums[index][2]+=values.shape[1]
                return output
            if index!=self.site:return output
            target_mean,target_std=self.targets[index]
            if self.mode=='identity':target_mean,target_std=mean,std
            transformed=(values-mean)/std*target_std+target_mean
            if self.mode=='patch':transformed[0]=values[0]
            return transformed.to(output.dtype)
        return run

    def freeze(self):
        for i,(mean,std,count) in self.sums.items():
            assert count>0
            self.targets[i]=(mean/count,std/count)
        self.mode='native'

    def set(self,mode,site):self.mode=mode;self.site=site
    def close(self):
        for h in self.hooks:h.remove()
