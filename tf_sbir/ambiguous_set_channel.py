"""A partial report contains one population name and an unordered set of nuisance names."""

import torch


def report_likelihood(ids, population, background, keep_order=False):
    """Marginalize which reported word came from the population, without replacement for the others."""
    flat = ids.reshape(-1,ids.size(-1))
    if flat.size(1)>1 and (flat.sort(1).values.diff(dim=1)==0).any():
        raise ValueError("A partial report contains a repeated noun")
    if len(background.shape)!=1 or (background<=0).any() or torch.abs(background.sum()-1)>1e-10:
        raise ValueError("The background must be a positive normalized distribution")
    b = background[flat].double()
    k = flat.size(1)
    # Discount draws of the already-present subject. Integrate all possible orders of the distractors.
    weights = {}
    for i in range(k):
        weights[1 << i] = torch.ones((len(flat),1),device=b.device,dtype=b.dtype)
    if k>1 and not keep_order:
        states = torch.arange(1<<k,device=b.device)
        bit = torch.arange(k,device=b.device)
        masks = ((states[:,None] >> bit[None,:]) & 1).double()
        remaining = (1-b @ masks.T).clamp_min(1e-15)
        for size in range(2,k+1):
            for state in range(1,(1<<k)):
                if state.bit_count()!=size:
                    continue
                columns = [i for i in range(k) if state & (1<<i)]
                arr = torch.zeros((len(flat),size),device=b.device,dtype=b.dtype)
                for i in columns:
                    previous = state ^ (1<<i)
                    destinations = [j for j,word in enumerate(columns) if word!=i]
                    arr[:,destinations] += weights[previous]*(b[:,i]/remaining[:,previous])[:,None]
                weights[state] = arr
        law = weights[(1<<k)-1]
    elif k>1:
        law = torch.ones_like(b)
        for subject in range(k):
            rest = 1-b[:,subject]
            for i in range(k):
                if i!=subject:
                    law[:,subject] *= b[:,i]/rest
                    rest = rest-b[:,i]
        # The subject's insertion position in an ordered report is drawn uniformly.
        law /= k
    else:
        law = weights[1]
    # The null and every population see the same final set. The null factor is query-specific.
    null = (law*b).sum(1,keepdim=True)
    evidence = ((population.T[flat]*law[:,:,None]).sum(1))/null
    return evidence.reshape(*ids.shape[:-1],population.shape[0])


def sampled_sets(full_probs, k, count, query_ids, seed=42):
    """One deterministic Sobol design shared across images; never use a different sketch's posterior."""
    # query_ids is deliberately excluded from the common random numbers used on each distribution.
    if len(query_ids)!=len(full_probs):
        raise ValueError("Invalid query indexing")
    uniform = torch.quasirandom.SobolEngine(full_probs.size(-1),scramble=True,seed=seed).draw(count,dtype=torch.float64)
    gumbel = -(-uniform.clamp(1e-15,1-1e-15).log()).log().to(full_probs.device)
    return (full_probs.double().log()[:,None,:]+gumbel[None,:,:]).topk(k,dim=2,sorted=True).indices
