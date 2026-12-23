"""Public lexical masks; no benchmark identities or annotations."""
from nltk.corpus import wordnet as wn
PHYSICAL={'noun.animal','noun.artifact','noun.food','noun.plant','noun.object','noun.person','noun.body'}
def public_lexical_indices(words,mode):
 if mode=='all':return list(range(len(words)))
 selected=[]
 for i,w in enumerate(words):
  senses=wn.synsets(w.replace(' ','_'),pos=wn.NOUN)
  if mode=='nouns' and senses:selected.append(i)
  elif mode=='physical' and any(s.lexname() in PHYSICAL for s in senses):selected.append(i)
 assert mode in ['nouns','physical']
 return selected
