import torch

def histograms(labels,groups,classes):
    counts=torch.zeros((int(groups.max())+1,classes),device='cuda')
    counts.index_put_((groups.cuda(),labels.cuda()),torch.ones(len(labels),device='cuda'),accumulate=True)
    sizes=counts.sum(1);assert (sizes>0).all()
    hist=counts/sizes[:,None];purity=hist.max(1).values
    for i in range(len(counts)):
        direct=torch.bincount(labels[groups==i],minlength=classes).cuda()
        assert torch.equal(direct,counts[i])
    assert float((hist.sum(1)-1).abs().max())<2e-6
    return hist,dict(groups=len(counts),image_weighted_purity=float(counts.max(1).values.sum()/sizes.sum()),
        macro_purity=float(purity.mean()),mixed_image_fraction=float(sizes[purity<1].sum()/sizes.sum()),
        counts=counts.int().cpu().tolist(),count_enumeration_verified=True)