"""Remove a shared source-text direction before positive semantic decomposition."""
import torch
from torch.nn.functional import normalize
from text_pursuit import TextPursuit

class TextCenteredPursuit(TextPursuit):
    def __init__(self,encoder,words,source_rank=32,target_rank=1):
        super().__init__(encoder,words,source_rank,target_rank)
        _,_,vh=torch.linalg.svd(self.dictionary,full_matrices=False)
        self.common_axis=vh[:1].T.contiguous()
        self.dictionary=normalize(self.dictionary-(self.dictionary@self.common_axis)@self.common_axis.T,dim=-1)

    def prepare_query(self,sketches):
        query=super().prepare_query(sketches)
        return normalize(query-(query@self.common_axis)@self.common_axis.T,dim=-1)

    @torch.inference_mode()
    def variants(self,sketches):
        return {name.replace('pursuit_','centered_'):value for name,value in super().variants(sketches).items()}
