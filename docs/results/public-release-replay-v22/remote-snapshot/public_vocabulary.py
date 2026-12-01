"""Prepare public vocabulary embeddings without any benchmark metadata."""
import hashlib,json
import torch
from vocabulary_expansion import expanded_vocabulary
from synonym_partition import partition_representatives

@torch.inference_mode()
def prepare_vocabulary(encoder,words,drawing,photo,mode='identity',partition_mode='identity',gallery=None):
    assert len(words)==len(drawing)==len(photo)
    assert mode in ['identity','parent1','parent2','frequency2000']
    if mode=='frequency2000':
        from frequency_vocabulary import candidates
        extra,_=candidates(words)
        expanded=list(words)+extra[:2000]
    else:expanded=list(words) if mode=='identity' else expanded_vocabulary(words,int(mode[-1]))
    extra=expanded[len(words):]
    if extra:
        drawing=torch.cat([drawing,encoder.encode(['a drawing of a '+w+'.' for w in extra])])
        photo=torch.cat([photo,encoder.encode(['a photo of the '+w+'.' for w in extra])])
    assert len(expanded)==len(drawing)==len(photo)
    before_partition=len(expanded)
    if partition_mode!='identity':
        assert partition_mode!='gallery' or gallery is not None
        selected,_=partition_representatives(expanded,photo,gallery,partition_mode)
        expanded=[expanded[i] for i in selected]
        ids=torch.tensor(selected,device=drawing.device)
        drawing=drawing[ids];photo=photo[ids]
    metadata={'mode':mode,'original_words':len(words),'added_words':len(extra),
              'partition_mode':partition_mode,'before_partition':before_partition,
              'expanded_words':len(expanded),
              'vocabulary_sha256':hashlib.sha256(json.dumps(expanded,ensure_ascii=True).encode()).hexdigest()}
    return expanded,drawing,photo,metadata
