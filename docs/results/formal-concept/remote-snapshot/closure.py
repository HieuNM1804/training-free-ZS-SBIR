import torch

def close(query,gallery):
    extent=query.float()@gallery.float().T==query.sum(1,keepdim=True)
    count=extent.sum(1,keepdim=True)
    intent=extent.float()@gallery.float()==count
    restored=intent.float()@gallery.float().T==intent.sum(1,keepdim=True)
    assert torch.equal(extent,restored)
    intent_again=restored.float()@gallery.float()==restored.sum(1,keepdim=True)
    assert torch.equal(intent,intent_again)
    assert (intent|~query).all()
    return extent,intent

def fixture():
    gallery=torch.tensor([[1,1,0],[1,0,1],[1,1,1]],dtype=torch.bool)
    query=torch.tensor([[0,1,0],[1,0,0],[0,0,0],[0,1,1]],dtype=torch.bool)
    ext,intent=close(query,gallery)
    for i,row in enumerate(query):
        expected=torch.tensor([all((not bool(row[j])) or bool(g[j]) for j in range(3)) for g in gallery])
        assert torch.equal(ext[i],expected)
        common=gallery[expected].all(0)
        assert torch.equal(intent[i],common)
    empty_query=torch.tensor([[0,1,1]],dtype=torch.bool)
    e,c=close(empty_query,gallery[:2]);assert not e.any() and c.all()
    return dict(direct_set_comparison=True,empty_extent_universal_intent=True,
        extent_invariant=True,idempotent=True,extensive=True)

def binary_report(features,bank,k,sketch=False):
    ids=[]
    for x in features.split(128):
        p=(100*x.cuda()@bank.T).softmax(-1)
        if sketch:p=p.mean(1)
        ids.append(p.topk(k,dim=-1).indices)
    indices=torch.cat(ids);result=torch.zeros(len(features),len(bank),device=bank.device,dtype=torch.bool)
    result.scatter_(1,indices,True)
    return result
