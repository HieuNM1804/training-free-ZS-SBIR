"""Public WordNet noun expansion ranked only by the corpus lemma counts."""
from collections import Counter
import torch
from nltk.corpus import wordnet as wn
from vocabulary_expansion import normalize_lemma

def candidates(words):
    existing=set(words);counts=Counter()
    for synset in wn.all_synsets(pos=wn.NOUN):
        for lemma in synset.lemmas():
            word=normalize_lemma(lemma.name())
            if word and word not in existing and lemma.count()>0:
                counts[word]+=lemma.count()
    return sorted(counts,key=lambda w:(-counts[w],w)),counts

@torch.inference_mode()
def expand(encoder,words,drawing,photo,extra_words):
    if not extra_words:return list(words),drawing,photo
    assert not set(words).intersection(extra_words)
    db=encoder.encode(['a drawing of a '+w+'.' for w in extra_words])
    pb=encoder.encode(['a photo of the '+w+'.' for w in extra_words])
    return list(words)+list(extra_words),torch.cat([drawing,db]),torch.cat([photo,pb])
