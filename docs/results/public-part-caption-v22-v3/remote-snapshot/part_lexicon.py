from nltk.corpus import wordnet as wn
from vocabulary_expansion import normalize_lemma

def words_in(metadata):
 if 'selected_public_words' in metadata:return metadata['selected_public_words']
 if 'public_words' in metadata:return metadata['public_words']
 for value in metadata.values():
  if isinstance(value,dict):
   result=words_in(value)
   if result is not None:return result
 return None

def parts_of(word,limit):
 nodes=wn.synsets(word.replace(' ','_'),pos=wn.NOUN)[:1]
 found={}
 for node in nodes:
  for parent in [node]+sorted(node.hypernyms(),key=lambda s:s.name()):
   for part in parent.part_meronyms():
    for lemma in part.lemmas()[:1]:
     text=normalize_lemma(lemma.name())
     if text and text!=word:found[text]=max(found.get(text,0),lemma.count())
 return sorted(found,key=lambda s:(-found[s],s))[:limit]
