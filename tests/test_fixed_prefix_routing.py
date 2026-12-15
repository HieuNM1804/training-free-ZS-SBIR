"""Test the prompt edge intervention, tokenizer and archived geometry contract."""

import json

import torch
from torch.nn import functional as F

from tf_sbir import fixed_prefix_routing as fact
from experiments.fixed_prefix_routing import tokenize_bank


def test_reconstruct_only_the_approved_prompts():
    f = tokenize_bank.ROOT/"experiments/fixed_prefix_routing/tokens.json"
    data = json.loads(f.read_bytes())
    assert data["prompts"]==["a drawing of a {}.","a photo of the {}."]
    assert len(data["ids"][0])==len(data["ids"][1])==601
    # Check that the prefix boundary also preserves trailing punctuation merges.
    assert sum(s[-2]!=269 for s in data["ids"][0])==14
    for a,b in zip(*data["ids"],strict=True):
        assert a[5:]==b[5:]
        assert a[:5]==[49406,320,3610,539,320] and b[:5]==[49406,320,1125,539,518]
    for seq in data["ids"]:
        assert all(s[-1]==49407 for s in seq)


def test_hierarchical_read_matches_regular_attention_and_respects_causality():
    rng = torch.Generator().manual_seed(42)
    def sample(n):
        return torch.randn(2,3,n,8,generator=rng,dtype=torch.float64)
    q,k,v = (sample(4) for _ in range(3))
    a,b,u,w = (sample(5) for _ in range(4))
    for m,r,c in fact.CORNERS:
        out,mass = fact.paired_read(q,k,v,a,b,u,w,(m,r,c))
        ref = []
        for t in range(4):
            def score(x):
                return (q[:,:,t:t+1]@x.transpose(-2,-1))/8**.5
            keys = [a,b]
            gate = torch.cat([score(keys[m]),score(k[:,:,:t+1])],3).softmax(3)
            torch.testing.assert_close(gate[:,:,:,:5].sum(3),mass[:,:,t])
            route = score(keys[r]).softmax(3)
            mix = gate[:,:,:,:5].sum(3,keepdim=True)*(route@[u,w][c])
            ref.append(mix+gate[:,:,:,5:]@v[:,:,:t+1])
            if m==r:
                direct = gate@torch.cat(([u,w][c],v[:,:,:t+1]),2)
                torch.testing.assert_close(direct,out[:,:,t:t+1])
        torch.testing.assert_close(torch.cat(ref,2),out)


def test_shapley_additive_pair_and_triple_interactions():
    def y(m,r,c):
        return 4+2*m-3*r+2*c+6*m*c+9*m*r*c
    table = torch.tensor([y(*x) for x in fact.CORNERS],dtype=torch.double)
    torch.testing.assert_close(fact.shapley(table),torch.tensor([8.,0.,8.],dtype=table.dtype))
    torch.testing.assert_close(fact.shapley(table.flip(0)),-fact.shapley(table))
    # A constant dictionary shift has no effect on normalized name probability.
    rng = torch.Generator().manual_seed(77)
    cube = torch.randn(8,13,5,dtype=table.dtype,generator=rng)
    basis = torch.randn(5,dtype=table.dtype,generator=rng)
    blocks = fact.decompose(cube)
    torch.testing.assert_close(blocks[0].mean(1),blocks[1:].mean(2).sum(0))
    torch.testing.assert_close(((cube-cube.mean(1,keepdim=True))@basis).softmax(1),(cube@basis).softmax(1))


def test_equal_prefixes_remove_all_interventions():
    from baselines.text601_k8_sum.native_clip import CLIP
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        net = CLIP(32,32,1,64,16,10,20,64,1,2).float().eval().requires_grad_(False)
        ids = torch.tensor([[0,2,3,4,5,6,7,19,0,0],[0,2,3,4,5,6,8,11,19,0]])
        for same in (True,False):
            other = ids.clone()
            if not same:
                other[:,2] = 14
            x = torch.stack([ids,other])
            stages,final,mass,errors = fact.factor(net.state_dict(),x,blocks=2,heads=1)
            fn = F.normalize(net.encode_text(x.flatten(0,1)),dim=1).view(2,2,-1)
            torch.testing.assert_close(final,fn,atol=1e-5,rtol=0)
            torch.testing.assert_close(stages[-1,[0,7]],final,atol=1e-5,rtol=0)
            if same:
                torch.testing.assert_close(stages,stages[:,:1].expand_as(stages))
            assert errors.max()<1e-5 and torch.isfinite(mass).all()
