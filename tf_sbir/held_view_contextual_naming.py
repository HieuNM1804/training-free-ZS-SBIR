"""Read a word in one visual observation conditional on the name selected by another."""

import torch


def read_in_context(images, names, bank):
    # bank[context, candidate] contains two-order CLIP prompt embeddings.
    output = []
    for x,u in zip(images.split(32),names.split(32),strict=True):
        output.append((bank[u].float() @ x.float()[:,:,None]).squeeze(2))
    return torch.cat(output)


def context_reports(views, complete, native, bank, means, permutation, temperature):
    batch = len(views)
    z = views.reshape(-1,512).float()
    words = (z @ native.T).argmax(1).reshape(batch,2,2)
    own = words.flatten()
    other = words.flip(2).flatten()
    wrong = permutation[other]
    whole = complete.reshape(-1,512).float()
    whole_id = (whole @ native.T).argmax(1)
    grand = means.mean(0)
    direct = read_in_context(z,other,bank)
    no_diagonal = direct.clone()
    ni = torch.arange(len(z),device=z.device)
    no_diagonal[ni,other] = (z * (2*means[other]-grand)).sum(1)
    def halves(logits,scale=1.):
        # Each orientation predicts one distribution after combining its two reciprocal observations.
        return (temperature*scale*logits.reshape(batch,2,2,-1).mean(2)).softmax(-1).mean(1)
    def both(logits,scale=1.):
        return (temperature*scale*logits.reshape(batch,2,-1)).softmax(-1).mean(1)
    additive = z @ means.T
    random_read = read_in_context(z,wrong,bank)
    full_read = read_in_context(whole,whole_id,bank)
    full_additive = whole @ means.T
    native_halves = z @ native.T
    # Changing the nuisance main effect is constant over candidate names and disappears in softmax.
    shifted_wrong = random_read + (z*(means[other]-means[wrong])).sum(1,keepdim=True)
    perm_error = (halves(random_read)-halves(shifted_wrong)).abs().max().item()
    if perm_error>1e-5:
        raise ValueError("Permuting the interaction and preserving the nuisance main effect should be ranking equivalent")
    full_inputs = complete[:,:,None,:].expand(-1,-1,2,-1).reshape(-1,512)
    full_with_partial = read_in_context(full_inputs,own,bank)
    return {"opposite":halves(direct),"same_half":halves(read_in_context(z,own,bank)),
            "permuted":halves(random_read),"additive":halves(additive),
            "without_diagonal_interaction":halves(no_diagonal),"native_halves":halves(native_halves),
            "whole_context":both(full_read),"whole_additive":both(full_additive),
            "whole_permuted":both(read_in_context(whole,permutation[whole_id],bank)),
            "whole_with_partial_context":halves(full_with_partial),
            "opposite_scale2":halves(direct,2.),"permuted_scale2":halves(random_read,2.),
            "additive_scale2":halves(additive,2.),"whole_context_scale2":both(full_read,2.),
            "whole_additive_scale2":both(full_additive,2.)},words,perm_error
