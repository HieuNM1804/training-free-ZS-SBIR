"""Remove public concepts with a more specific public concept in the same list."""
from nltk.corpus import wordnet as wn

def public_leaf_vocabulary(words):
 senses=[wn.synsets(w.replace(' ','_'),pos=wn.NOUN)[:1] for w in words]
 ancestors=set()
 for group in senses:
  if group:
   for path in group[0].hypernym_paths():ancestors.update(path[:-1])
 kept=[];removed=[]
 for word,group in zip(words,senses):
  (removed if group and group[0] in ancestors else kept).append(word)
 return kept,removed
