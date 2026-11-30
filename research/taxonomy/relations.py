from functools import lru_cache
from nltk.corpus import wordnet as wn

@lru_cache(None)
def senses(word,mode):
    candidates=tuple(wn.synsets(word.lower().replace('-','_').replace(' ','_'),pos=wn.NOUN))
    return candidates[:1] if mode=='first' else candidates

@lru_cache(None)
def ancestors(synset):
    visited=set();stack=list(synset.hypernyms())+list(synset.instance_hypernyms())
    while stack:
        node=stack.pop()
        if node in visited:continue
        visited.add(node);stack.extend(node.hypernyms());stack.extend(node.instance_hypernyms())
    return frozenset(visited)

@lru_cache(None)
def relation(a,b,mode):
    sa=senses(a,mode);sb=senses(b,mode)
    if not sa or not sb:return 0
    if set(sa)&set(sb):return 1
    a_general=any(x in ancestors(y) for x in sa for y in sb)
    b_general=any(y in ancestors(x) for x in sa for y in sb)
    if a_general and b_general:return 4
    if a_general:return 2
    if b_general:return 3
    return 5

def verify():
    dog=wn.synset('dog.n.01');animal=wn.synset('animal.n.01')
    assert animal in ancestors(dog) and dog not in ancestors(animal)
    assert relation('dog','dog','first')==1
    assert relation('animal','dog','first')==2 and relation('dog','animal','first')==3
    assert relation('not_a_real_lexical_item','dog','first')==0
    return dict(known_ancestry=True,identity=True,missing=True)
