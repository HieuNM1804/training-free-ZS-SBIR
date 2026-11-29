"""Sampled algebra and batch checks for the restoration operation."""
import torch
from circuits import constant_image

@torch.inference_mode()
def verify_reader(reader,pixels,text):
    result={}
    for name,value in [('white',1.),('gray',.5)]:
        ids,scores,native,error=reader.read(constant_image(value),text)
        self_error=scores[name].abs().max().item()
        assert self_error<1e-5,(name,self_error)
        result[name+'_self_error']=self_error
    ids,batch,_,tail_error=reader.read(pixels,text)
    singles={name:[] for name in batch}
    for i,x in enumerate(pixels):
        single_ids,scores,_,_=reader.read(x[None],text)
        assert torch.equal(ids[i:i+1],single_ids)
        for name in scores:singles[name].append(scores[name])
    errors={name:(batch[name]-torch.cat(singles[name])).abs().max().item() for name in batch}
    assert max(errors.values())<1e-5,errors
    result.update(batch_max_errors=errors,tail_error=tail_error)
    return result
