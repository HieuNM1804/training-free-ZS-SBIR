"""A deterministic knee on a public gallery coverage curve, without labels."""

def knee_size(curve,horizon):
    limit=min(horizon,len(curve))
    assert limit>0 and curve[limit-1]>0
    gaps=[curve[i]/curve[limit-1]-(i+1)/limit for i in range(limit)]
    selected=max(range(limit),key=lambda i:gaps[i])+1
    assert 1<=selected<=limit
    return selected,{'rule':'normalized_chord_distance','horizon':horizon,
                     'effective_horizon':limit,'selected_size':selected,
                     'normalized_gap':gaps[selected-1],
                     'coverage_at_selection':curve[selected-1],
                     'coverage_at_horizon':curve[limit-1]}
