"""A deterministic pruned WordNet tree over public selected concept names."""
from nltk.corpus import wordnet as wn

def public_tree(words,depth=None):
    tree={}
    for index,word in enumerate(words):
        senses=wn.synsets(word.replace(' ','_'),pos=wn.NOUN)
        path=[]
        if senses:
            paths=senses[0].hypernym_paths()
            chosen=min(paths,key=lambda p:(len(p),tuple(s.name() for s in p)))
            path=[s for s in chosen if s.min_depth()>=3]
            if depth is not None:path=path[-depth:]
        node=tree
        for synset in path:
            key=('node',synset.name(),synset.lemma_names()[0].replace('_',' '))
            node=node.setdefault(key,{})
        node[('leaf',index,word)]={}
    nodes=[];groups=[];leaf_paths={}
    def walk(children,ancestors):
        while len(children)==1:
            key,sub=next(iter(children.items()))
            if key[0]=='leaf':break
            children=sub
        indices=[];records=[]
        for key,sub in children.items():
            while key[0]!='leaf' and len(sub)==1:
                key,sub=next(iter(sub.items()))
            identifier=len(nodes);nodes.append({'type':key[0],'key':key[1],'word':key[2]})
            indices.append(identifier);records.append((identifier,key,sub))
        groups.append(indices)
        for identifier,key,sub in records:
            current=ancestors+[identifier]
            if key[0]=='leaf':leaf_paths[key[1]]=current
            else:walk(sub,current)
    walk(tree,[])
    assert set(leaf_paths)==set(range(len(words)))
    assert sum(len(group) for group in groups)==len(nodes)
    assert all(leaf_paths[i][-1] in range(len(nodes)) for i in leaf_paths)
    return nodes,groups,[leaf_paths[i] for i in range(len(words))]
