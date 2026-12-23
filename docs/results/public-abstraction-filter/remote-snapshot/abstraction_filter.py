"""Benchmark-independent WordNet depth filters for public concept names."""
from nltk.corpus import wordnet as wn

def abstraction_indices(words,maximum_depth,minimum_depth=3):
    retained=[]
    for i,word in enumerate(words):
        senses=wn.synsets(word.replace(' ','_'),pos=wn.NOUN)
        # First dictionary sense, fixed before looking at retrieval scores.
        if senses and minimum_depth<=senses[0].min_depth()<=maximum_depth:
            retained.append(i)
    return retained
