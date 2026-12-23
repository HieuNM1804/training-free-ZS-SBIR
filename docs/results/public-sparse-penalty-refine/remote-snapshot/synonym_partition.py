"""Public noun equivalence groups; select one existing label per group."""
import torch
from nltk.corpus import wordnet as wn

def noun_groups(words):
    groups={}
    for i,word in enumerate(words):
        senses=wn.synsets(word.replace(' ','_'),pos=wn.NOUN)
        key=('sense',senses[0].name()) if senses else ('word',word)
        groups.setdefault(key,[]).append(i)
    return list(groups.values())

@torch.inference_mode()
def partition_representatives(words,photo_bank,gallery,mode):
    assert mode in ['identity','first','shortest','gallery']
    if mode=='identity':return list(range(len(words))),{'groups':len(words),'removed':0}
    groups=noun_groups(words)
    mass=None
    if mode=='gallery':
        mass=torch.zeros(len(words),device=gallery.device)
        for batch in gallery.split(256):mass+=(100*(batch@photo_bank.T)).softmax(1).sum(0)
        mass=mass.cpu()
    selected=[]
    for group in groups:
        if mode=='first':choice=group[0]
        elif mode=='shortest':choice=min(group,key=lambda i:(len(words[i].split()),len(words[i]),i))
        else:choice=max(group,key=lambda i:float(mass[i]))
        selected.append(choice)
    selected.sort()
    assert len(selected)==len(set(selected))==len(groups)
    return selected,{'groups':len(groups),'removed':len(words)-len(groups),'mode':mode,
                     'equivalent_words':[[words[i] for i in g] for g in groups if len(g)>1]}
