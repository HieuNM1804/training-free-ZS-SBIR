import ast,operator,math
from pathlib import Path
import torch
import torch.nn.functional as F
from cache import Cache

@torch.inference_mode()
def fixture():
    root=Path(__file__).parent
    source=(root/'prior_art/tda_runner.py').read_text()
    assert source.count('.half()')==2
    tree=ast.parse(source.replace('.half()','.float()'))
    selected=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('update_cache','compute_cache_logits')]
    assert len(selected)==2
    scope=dict(torch=torch,F=F,operator=operator)
    exec(compile(ast.Module(body=selected,type_ignores=[]),'author_TDA_FP32','exec'),scope)
    gen=torch.Generator().manual_seed(137)
    features=F.normalize(torch.randn(48,16,generator=gen),dim=1).cuda()
    logits=(3*torch.randn(48,7,generator=gen)).cuda();probs=logits.softmax(-1)
    losses=-(probs*probs.log()).sum(1);pred=logits.argmax(1)
    own=Cache(7,16,'cuda');pos={};neg={};maximum=0.
    weights=torch.empty(16,7,device='cuda')
    for i in range(len(features)):
        p=int(pred[i]);h=float(losses[i]);x=features[i:i+1];prob=probs[i:i+1]
        own.insert(p,x[0],h,prob[0])
        scope['update_cache'](pos,p,[x,h],3)
        if .2<h/math.log2(7)<.5:scope['update_cache'](neg,p,[x,h,prob],2,True)
        a,b=own.corrections(x[0])
        expected_a=scope['compute_cache_logits'](x,pos,2.,5.,weights)[0]
        expected_b=scope['compute_cache_logits'](x,neg,.117,1.,weights,(.03,1.))[0] if neg else torch.zeros_like(a)
        maximum=max(maximum,float((a-expected_a).abs().max()),float((b-expected_b).abs().max()))
        assert own.pn.sum()==sum(len(v) for v in pos.values())
        assert own.nn.sum()==sum(len(v) for v in neg.values())
    assert maximum<2e-6 and own.neg_eligible>0
    return dict(author_equation_max_error=maximum,steps=48,negative_eligible=own.neg_eligible,
        precision_change='Only two author half casts replaced by float',counts_verified=True)
