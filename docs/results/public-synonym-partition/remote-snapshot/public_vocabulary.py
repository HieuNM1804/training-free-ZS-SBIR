"""Prepare public vocabulary embeddings without any benchmark metadata."""
import hashlib,json
import torch
from vocabulary_expansion import expanded_vocabulary

@torch.inference_mode()
def prepare_vocabulary(encoder,words,drawing,photo,mode='identity'):
    assert len(words)==len(drawing)==len(photo)
    assert mode in ['identity','parent1','parent2']
    expanded=list(words) if mode=='identity' else expanded_vocabulary(words,int(mode[-1]))
    extra=expanded[len(words):]
    if extra:
        drawing=torch.cat([drawing,encoder.encode(['a drawing of a '+w+'.' for w in extra])])
        photo=torch.cat([photo,encoder.encode(['a photo of the '+w+'.' for w in extra])])
    assert len(expanded)==len(drawing)==len(photo)
    metadata={'mode':mode,'original_words':len(words),'added_words':len(extra),
              'expanded_words':len(expanded),
              'vocabulary_sha256':hashlib.sha256(json.dumps(expanded,ensure_ascii=True).encode()).hexdigest()}
    return expanded,drawing,photo,metadata
