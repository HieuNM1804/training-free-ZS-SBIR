import ast,math
from pathlib import Path
import torch

def load_author(namespace=None):
    tree=ast.parse((Path(__file__).parent/'reference_shuffle.py').read_text())
    fun=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='batch_hedge_v6_images')
    ns={'torch':torch,'math':math} if namespace is None else namespace
    exec(compile(ast.Module(body=[fun],type_ignores=[]),'author_shuffle','exec'),ns)
    return ns['batch_hedge_v6_images']

class RecordedTorch:
    def __init__(self):self.draws=[]
    def __getattr__(self,name):return getattr(torch,name)
    def randint(self,*args,**kwargs):
        value=torch.randint(*args,**kwargs);self.draws.append(value.clone());return value

def fixture():
    recorder=RecordedTorch();fn=load_author({'torch':recorder,'math':math})
    ids=torch.arange(23*49).reshape(23,1,7,7).float()
    images=ids.repeat(1,3,1,1).repeat_interleave(2,2).repeat_interleave(2,3)
    torch.manual_seed(137);result=fn(images,patch_size=2)
    assert result.shape==(3,3,14,14)
    cursor=0;expected=[]
    for m in range(3):
        base=int(recorder.draws[cursor]);indices=recorder.draws[cursor+1].clone();cursor+=2
        while (indices==base).any():
            mask=indices==base;indices[mask]=recorder.draws[cursor];cursor+=1
        output=torch.empty_like(images[0])
        for patch,source in enumerate(indices.tolist()):
            row,col=divmod(patch,7)
            output[:,2*row:2*row+2,2*col:2*col+2]=images[source,:,2*row:2*row+2,2*col:2*col+2]
            assert source!=base
        expected.append(output)
    assert cursor==len(recorder.draws)
    error=float((result-torch.stack(expected)).abs().max());assert error==0
    return dict(author_patch_provenance_error=error,output_images=3,same_positions=True,base_excluded=True)
