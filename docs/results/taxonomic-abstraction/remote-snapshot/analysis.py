import torch
from relations import relation

def read_words(x,bank):
    if x.ndim==2:x=x[:,None,:]
    ids=[]
    for batch in x.split(128):
        p=(100*batch.cuda()@bank.cuda().T).softmax(-1).mean(1)
        ids.append(p.argmax(1).cpu())
    return torch.cat(ids)

def summarize(qwords,gwords,indices,labels,mode):
    codes=torch.tensor([relation(a,gwords[i],mode) for a,i in zip(qwords,indices.tolist())])
    reverse=torch.tensor([relation(gwords[i],a,mode) for a,i in zip(qwords,indices.tolist())])
    inverse=torch.tensor([0,1,3,2,4,5])
    assert torch.equal(reverse,inverse[codes])
    same=torch.tensor([a==gwords[i] for a,i in zip(qwords,indices.tolist())])
    mapped=codes!=0;count=int(mapped.sum());result=dict(pairs=len(codes),mapped_pairs=count,
        mapping_fraction=float(mapped.float().mean()),exact_word=float(same.float().mean()))
    for code,name in enumerate(('unmapped','shared_synset','sketch_general','photo_general','ambiguous','unrelated')):
        mask=codes==code
        result[name]=dict(all_pairs=float(mask.float().mean()),
            mapped_pairs=float(mask[mapped].float().mean()) if count else None,
            class_macro=float(torch.stack([mask[labels==c].float().mean() for c in labels.unique()]).mean()))
    return result,codes
