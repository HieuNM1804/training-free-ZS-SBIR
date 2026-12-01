"""Deterministic public WordNet expansion without target class metadata."""
import unicodedata
from nltk.corpus import wordnet as wn

def normalize_lemma(lemma):
    word=unicodedata.normalize('NFKC',lemma.replace('_',' ')).lower()
    return word if word.isascii() and word.strip() else None

def expanded_vocabulary(words,depth=1,senses=1,include_synonyms=False):
    existing=set(words);added=set()
    for word in words:
        frontier=wn.synsets(word.replace(' ','_'),pos=wn.NOUN)[:senses]
        if include_synonyms:
            for node in frontier:
                for lemma in node.lemma_names()[:4]:
                    candidate=normalize_lemma(lemma)
                    if candidate and candidate not in existing:added.add(candidate)
        visited=set(frontier)
        for _ in range(depth):
            parents=[]
            for node in frontier:
                for parent in node.hypernyms()+node.instance_hypernyms():
                    if parent in visited or parent.min_depth()<3:continue
                    visited.add(parent);parents.append(parent)
                    candidate=normalize_lemma(parent.lemma_names()[0])
                    if candidate and candidate not in existing:added.add(candidate)
            frontier=parents
    result=list(words)+sorted(added)
    assert len(result)==len(set(result))
    assert result[:len(words)]==list(words)
    return result

def public_variants(words):
    return {'identity':list(words),
            'parent1':expanded_vocabulary(words,1),
            'parent2':expanded_vocabulary(words,2),
            'parent2_synonyms':expanded_vocabulary(words,2,include_synonyms=True),
            'parent2_three_senses':expanded_vocabulary(words,2,senses=3)}
