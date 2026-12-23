"""Public WordNet ancestors, without benchmark names or labels."""
from nltk.corpus import wordnet as wn

def ancestors(word,maximum_steps=6):
    senses=wn.synsets(word.replace(' ','_'),pos=wn.NOUN)
    if not senses:return []
    visited={senses[0]};frontier=[senses[0]];records={}
    for distance in range(1,maximum_steps+1):
        following=[]
        for node in frontier:
            for parent in sorted(node.hypernyms()+node.instance_hypernyms(),key=lambda s:s.name()):
                if parent in visited or parent.min_depth()<3:continue
                visited.add(parent);following.append(parent)
                for lemma in parent.lemmas()[:4]:
                    text=lemma.name().replace('_',' ')
                    if not text.isascii() or text==word:continue
                    record={'text':text,'depth':parent.min_depth(),'distance':distance,'public_count':lemma.count()}
                    old=records.get(text)
                    if old is None or record['depth']<old['depth']:records[text]=record
        frontier=following
    return sorted(records.values(),key=lambda r:(r['depth'],-r['public_count'],len(r['text']),r['text']))
