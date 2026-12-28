"""Fully crossed paired diagnostics with equal weight per opponent photo source."""

import torch


FIELDS = ("margin", "individual", "assignment", "both", "same_choice", "neither",
          "common_square", "matched_square", "ties")
CROSS = ("self", "words", "detail", "both", "word_change", "detail_change",
         "interaction", "association", "choice", "choice_swapped", "self_only")
ARMS = ("locked","native","uniform","shuffled")


def win(x):
    return (x>0).double()+.5*(x==0).double()


def weights(index):
    count = torch.bincount(index)
    same = index[:,None]==index[None]
    distinct = (~same).double()/count[index][None]/(len(count)-1)
    own = same.double()-torch.eye(len(index),device=index.device,dtype=torch.double)
    redraw = own/(count[index]-1).clamp_min(1)[:,None]
    return distinct,redraw


def paired(table, index, weight):
    z = table.double()[:,index]
    a = z.diagonal()[:,None]-z
    b = a.T
    x,y = win(a),win(b)
    rows = (a, x, win(a+b), x*y, x*(1-y)+y*(1-x), (1-x)*(1-y),
            ((a-b)/2).square(), ((a+b)/2).square(), (a==0).double())
    return torch.stack([(r*weight).sum(1) for r in rows],1)


def crossed(s,p,g,b,y,index,groups):
    """Hold photo i fixed. Compare (detail_i, law_j) with (detail_j, law_i)."""
    # Axes: photo, query, word. g gives one basis per unique source, b gives directions.
    coords = s@g
    value = (coords@b).square()
    profiles = b
    joint = y[:,None]*p[None]
    joint = joint/joint.sum(-1,keepdim=True)
    direct = (value*joint).sum(-1)
    rows = torch.arange(len(index),device=index.device)
    a = direct[index,rows][:,None]
    # Shared word weights under the other sketch depend on the fixed photo.
    numer = (value[index,rows]*y[index])@p.T
    b = numer/(y[index]@p.T)
    # Fix the law of the recipient while varying the detail of the other drawing.
    selected = profiles[index]
    moment = (selected*joint[index,rows][:,None])@selected.transpose(1,2)
    coord = coords[index]
    c = ((coord@moment)*coord).sum(-1)
    d = direct[index]
    ab = a-b
    ac = a-c
    interaction = (a-b-c+d)/2
    assert torch.isfinite(interaction).all()
    # Two drawings of the same source have no preference between identical photo columns.
    duplicate = index[:,None]==index[None]
    same = (a-d.T)+(a-d.T).T
    swapped = (b-c.T)+(b-c.T).T
    torch.testing.assert_close(same-swapped,((a-b+c-d)+(a-b+c-d).T),rtol=1e-7,atol=1e-10)
    same[duplicate] = 0
    swapped[duplicate] = 0
    values = (a,b,c,d,ab,ac,interaction,win(interaction),win(same),win(swapped),win(ab))
    return [torch.stack([(r*w).sum(1) for r in values],1) for w in groups]
