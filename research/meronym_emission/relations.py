from nltk.corpus import wordnet as wn

def senses(word,all_senses):
    result=wn.synsets(word.lower().replace(' ','_'),pos=wn.NOUN)
    return result if all_senses else result[:1]

def parts(roots,inherited):
    ancestors=set(roots);frontier=set(roots)
    if inherited:
        for _ in range(2):
            frontier={p for s in frontier for p in s.hypernyms()+s.instance_hypernyms()}-ancestors
            ancestors.update(frontier)
    result=set();frontier=ancestors;edges=[]
    for _ in range(2 if inherited else 1):
        following=set()
        for s in frontier:
            for p in s.part_meronyms():
                assert s in p.part_holonyms(),(s,p)
                edges.append((s.name(),p.name()));following.add(p)
        frontier=following-result;result.update(following)
    return result,edges

def mapping(words,classes,all_senses,inherited):
    vocabulary=[set(senses(w,all_senses)) for w in words];rows=[]
    for name in classes:
        roots=senses(name,all_senses);members,edges=parts(roots,inherited)
        indices=[i for i,ss in enumerate(vocabulary) if ss&members]
        rows.append(dict(class_name=name,synsets=[s.name() for s in roots],indices=indices,words=[words[i] for i in indices],part_synsets=sorted(s.name() for s in members),checked_edges=edges))
    return rows
