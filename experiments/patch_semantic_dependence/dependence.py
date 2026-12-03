import torch
from torch.nn.functional import normalize

def bdc(x):
    d=torch.cdist(x.transpose(-1,-2),x.transpose(-1,-2),p=2,compute_mode='donot_use_mm_for_euclid_dist')
    return d-d.mean(-1,keepdim=True)-d.mean(-2,keepdim=True)+d.mean((-1,-2),keepdim=True)

def cosine(x,y):
    return (normalize(x.flatten(1),dim=-1)*normalize(y.flatten(1),dim=-1)).sum(-1)

def scores(sketch,photo):
    sketch=sketch.double();photo=photo.double()
    gen=torch.Generator().manual_seed(137)
    permutations=torch.stack([torch.randperm(49,generator=gen) for _ in range(8)],-1).to(sketch.device)
    columns=torch.arange(8,device=sketch.device).expand(49,8)
    shuffled=[x[:,permutations,columns] for x in [sketch,photo]]
    centered=[x-x.mean(1,keepdim=True) for x in [sketch,photo]]
    cov=[x.transpose(-1,-2)@x/49 for x in centered]
    return dict(dependence=cosine(bdc(sketch),bdc(photo)),mean_profile=cosine(sketch.mean(1),photo.mean(1)),
                covariance=cosine(cov[0],cov[1]),shuffled_dependence=cosine(bdc(shuffled[0]),bdc(shuffled[1])))

def invariants(sketch,photo):
    native=scores(sketch,photo)['dependence'];reverse=scores(sketch.flip(1),photo.flip(1))['dependence']
    concepts=scores(sketch.flip(2),photo.flip(2))['dependence']
    self_score=scores(sketch,sketch)['dependence']
    checks=dict(row_permutation=float((native-reverse).abs().max()),column_permutation=float((native-concepts).abs().max()),self_score=float((self_score-1).abs().max()))
    assert max(checks.values())<1e-10,checks
    return checks
