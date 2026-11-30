import ast
from pathlib import Path
from types import SimpleNamespace
import torch

def author_functions():
    root=Path(__file__).parent;ns={'torch':torch};events=[]
    for filename,names in [('reference_ttas_base.py',['confidence_filter']),('reference_utils_tools.py',['break_sample_tie','greedy_break'])]:
        tree=ast.parse((root/filename).read_text())
        nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
        exec(compile(ast.Module(body=nodes,type_ignores=[]),filename,'exec'),ns)
    fallback=ns['break_sample_tie']
    def instrument(ties,logit,device):
        winner=fallback(ties,logit,device);events.append(dict(fallback=True,ties=[int(v) for v in ties],winner=int(winner),outside_ties=int(winner) not in [int(v) for v in ties]))
        return winner
    ns['break_sample_tie']=instrument
    tree=ast.parse((root/'reference_ttas_zero.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Zero')
    fun=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='zero')
    exec(compile(ast.Module(body=[fun],type_ignores=[]),'author_zero','exec'),ns)
    return ns,events

class Voter:
    def __init__(self,bank):
        self.ns,self.events=author_functions();self.bank=bank
        self.proxy=SimpleNamespace(z_txt=bank,gamma=.3,model=SimpleNamespace(temp=.01,get_image_features=lambda x:x))

    @torch.inference_mode()
    def __call__(self,features):
        logits=features@self.bank.T;p=(logits/.01).softmax(1)
        entropy=-(p*p.log()).sum(1);assert torch.isfinite(entropy).all()
        order=entropy.argsort();selected=order[:19];remaining=order[19:]
        before=len(self.events);zero=self.ns['zero'](self.proxy,features)[0]
        assert torch.isfinite(zero).all() and zero.sum()>0
        raw=(logits[selected]/torch.finfo(logits.dtype).eps).softmax(1).sum(0)
        tied=torch.where(raw==raw.max())[0];event=dict(tied=len(tied)>1,fallback=len(self.events)>before,raw_mass=float(raw.sum()),final_mass=float(zero.sum()))
        if len(tied)==1:assert torch.equal(zero,raw)
        else:assert abs(float(zero.sum()-raw.sum())-1)<1e-5
        result=dict(standard=p[0],mean64=p.mean(0),selected_mean=p[selected].mean(0),zero=zero/zero.sum(),remaining_mean=p[remaining].mean(0))
        return result,dict(entropy=entropy.cpu(),order=order.cpu(),predictions=logits.argmax(1).cpu(),event=event)

def fixture():
    voter=Voter(torch.eye(4));f=torch.zeros(64,4);f[:,0]=.5
    _,diag=voter(f);assert not diag['event']['tied']
    f[:10]=torch.tensor([.5,0,0,0]);f[10:19]=torch.tensor([0,.5,0,0])
    f[19:]=torch.tensor([0,0,.1,0]);out,_=voter(f)
    assert int(out['zero'].argmax())==0
    ns,events=author_functions();winner=ns['greedy_break']([torch.tensor(0),torch.tensor(1)],torch.tensor([[0.,1.,6.,4.,3.]]),torch.device('cpu'))
    assert len(events)==1 and events[0]['outside_ties']
    return dict(unique_vote_fixture=True,majority_fixture=True,released_fallback_event=events[0])
