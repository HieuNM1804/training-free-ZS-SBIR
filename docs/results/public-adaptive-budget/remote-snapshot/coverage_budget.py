"""Public gallery coverage selects vocabulary size without query annotations."""
import torch
from inference import PublicTextIndex
from lexical_filter import public_lexical_indices
from coverage_scale import coverage_order

@torch.inference_mode()
def coverage_curve(gallery,words,drawing,photo,configuration,maximum=128):
    ids=torch.tensor(public_lexical_indices(words,configuration.lexical_filter),device=gallery.device)
    index=PublicTextIndex(gallery,drawing[ids],photo[ids])
    order,trace=coverage_order(index,budget=maximum,pool=configuration.pool,
                               temperature_scale=configuration.coverage_scale)
    curve=[value/len(gallery) for value in trace['coverage_objective']]
    assert len(curve)==len(order) and all(a<=b+1e-6 for a,b in zip(curve,curve[1:]))
    return curve,{'coverage_curve':curve,'selected_words':[words[int(ids[i])] for i in order],
                  'gallery_images':len(gallery),'eligible_words':len(ids),
                  'maximum':maximum,'pool':configuration.pool}

def coverage_size(curve,threshold):
    assert 0<threshold<=1 and curve
    size=next((i+1 for i,value in enumerate(curve) if value>=threshold),len(curve))
    return size,{'threshold':threshold,'selected_size':size,'achieved':curve[size-1],
                 'target_reached':curve[size-1]>=threshold}
