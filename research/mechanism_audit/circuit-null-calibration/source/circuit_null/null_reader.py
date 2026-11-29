"""Fixed-count random circuit controls; no claim of exchangeable p-values."""
import sys
from pathlib import Path
import torch
P=Path('/kaggle/working/clip-rank')
sys.path.insert(0,str(P/'causal-response-identification'))
from encoder import CausalEncoder

class NullReader(CausalEncoder):
    def __init__(self,model,count=32,replicates=16):
        super().__init__(model)
        gen=torch.Generator().manual_seed(7142)
        width=self.block.mlp.c_proj.weight.shape[1]
        self.groups=[torch.randperm(width,generator=gen)[:count].cuda() for _ in range(replicates)]

    def effects(self,x,text):
        states=self(x)
        return (states[:,:1]-states[:,1:])@text.T
