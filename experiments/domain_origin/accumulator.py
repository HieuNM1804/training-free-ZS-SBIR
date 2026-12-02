"""Double precision class statistics from unchanged frozen activations."""
import torch
from torch.nn.functional import normalize


class Accumulator:
    def __init__(self,classes):
        self.classes=classes
        self.counts=torch.zeros(len(classes),device='cuda',dtype=torch.float64)
        self.sums={}

    def add(self,labels,values):
        self.counts.index_add_(0,labels,torch.ones(len(labels),device='cuda',dtype=torch.float64))
        for name,value in values.items():
            if name not in self.sums:
                self.sums[name]=torch.zeros((len(self.classes),)+tuple(value.shape[1:]),device='cuda',dtype=torch.float64)
            self.sums[name].index_add_(0,labels,value.double())

    def result(self):
        assert bool((self.counts>0).all())
        return dict(classes=self.classes,counts=self.counts.cpu(),
            means={k:(v/self.counts.reshape((-1,)+(1,)*(v.ndim-1))).cpu() for k,v in self.sums.items()})


def observations(reader,values):
    states=[reader.state[0]['incoming']]+[reader.state[i]['out'] for i in range(12)]
    centered=torch.stack([normalize(v-v.mean(-1,keepdim=True),dim=-1) for v in states],1)
    return dict(native=values['native'],components=values['components'],projected=values['intermediate'],centered=centered)
