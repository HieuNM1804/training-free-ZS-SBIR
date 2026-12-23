"""Public lexical abstraction on the sketch side; no benchmark metadata."""
import torch
from nltk.corpus import wordnet as wn
from calibration import transport_bias
from hypotheses import maximum_text_evidence

def parent_word(word, steps):
    senses = wn.synsets(word.replace(' ', '_'), pos=wn.NOUN)
    if not senses:
        return word
    node = senses[0]
    for _ in range(steps):
        parents = sorted(node.hypernyms()+node.instance_hypernyms(), key=lambda x:x.name())
        if not parents or parents[0].min_depth() < 3:
            break
        node = parents[0]
    return node.lemmas()[0].name().replace('_', ' ')

def source_groups(words, mode):
    result=[]
    for word in words:
        if mode=='head':
            head=word.split()[-1]
            group=[head if wn.synsets(head,pos=wn.NOUN) else word]
        elif mode.startswith('parent'):
            group=[parent_word(word,int(mode[-1]))]
        elif mode.startswith('latent'):
            group=list(dict.fromkeys([word]+[parent_word(word,j) for j in range(1,int(mode[-1])+1)]))
        else:
            assert mode=='identity';group=[word]
        result.append(group)
    return result

class AsymmetricPublicRetrieval:
    @torch.inference_mode()
    def __init__(self, base, gallery, encoder, mode):
        self.base=base.index
        c=base.metadata['configuration']
        groups=source_groups(self.base.words,mode)
        self.lengths=[len(group) for group in groups]
        self.source=encoder.encode([c['source_prompt'].format(w) for group in groups for w in group])
        self.bias=self.base.query_bias.clone()
        if c['correction_domain']=='source':
            evidence=self.project(gallery,False)
            if c['correction_kind']=='median':
                center=evidence.median(0).values;bias=-(center-center.mean())
            else: bias,_=transport_bias(evidence,c['correction_temperature'])
            self.bias=c['correction_strength']*bias
        self.metadata={'mode':mode,'source_groups':groups,'base':base.metadata}

    @torch.inference_mode()
    def project(self,query,correct=True):
        result=[]
        for part in query.split(128):
            block=torch.zeros((128,part.shape[1]),dtype=torch.float64,device=part.device)
            block[:len(part)]=part.double()
            raw=(block@self.source.double().T)[:len(part)].float()
            result.append(torch.stack([x.amax(1) for x in raw.split(self.lengths,dim=1)],1))
        result=torch.cat(result)
        return result+self.bias if correct else result

    @torch.inference_mode()
    def score(self,query):
        return maximum_text_evidence(self.project(query),self.base.photo_evidence,self.base.hypotheses,self.base.query_prior)
