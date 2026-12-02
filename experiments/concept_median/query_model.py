"""Robust aggregation of unchanged top-eight native CLIP concept hypotheses."""
import torch
from torch.nn.functional import normalize
from query import Baseline
from solver import geometric_median

class NativePosterior(Baseline):
    def __init__(self,constants,source,logit_scale):
        super().__init__(constants)
        assert source.shape==(601,512) and torch.isfinite(source).all()
        assert not source.requires_grad and 0<logit_scale<1000
        self.source=source.double();self.logit_scale=float(logit_scale)
        self.maximum_residual=0.0;self.maximum_iterations=0

    @torch.inference_mode()
    def inspect(self,sketches):
        outputs=[];statistics=[]
        for batch in sketches.split(64):
            raw=normalize(batch.double(),dim=-1)
            scores,ids=(raw@self.source.T).topk(8,dim=-1)
            probabilities=(self.logit_scale*scores).softmax(-1)
            points=self.target[ids]
            median,diagnostics=geometric_median(points,probabilities)
            self.maximum_residual=max(self.maximum_residual,diagnostics['maximum_optimality_residual'])
            self.maximum_iterations=max(self.maximum_iterations,diagnostics['iterations'])
            q=normalize(raw-(raw@self.domain)@self.domain.T,dim=-1)
            q=normalize(q-(q@self.common)@self.common.T,dim=-1)
            q=normalize((q@self.input_basis)*self.input_scale,dim=-1)
            mean=(probabilities[:,:,None]*points).sum(1)
            text=8*median
            transported=(q@self.rotation_left)@self.rotation_right
            text=0.9*text+0.1*transported
            text=normalize(((text@self.output_basis)*self.output_scale)@self.output_basis.T,dim=-1)
            outputs.append(normalize(text,dim=-1).float())
            move=(median-mean).norm(dim=-1)
            minimum_distance=(points-median[:,None]).norm(dim=-1).min(-1).values
            original=(probabilities*(points-mean[:,None]).norm(dim=-1)).sum(-1)
            final=(probabilities*(points-median[:,None]).norm(dim=-1)).sum(-1)
            statistics.append(torch.stack([move,(minimum_distance<1e-8).double(),original-final],-1))
        return torch.cat(outputs),torch.cat(statistics)

    def __call__(self,sketches):return self.inspect(sketches)[0]
