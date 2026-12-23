"""Public WordNet definitions as individual captions, without prompt ensembles."""
from pathlib import Path
import torch,nltk
from text_top1 import TextTop1
from text_posterior import TextPosterior

class GlossEncoder:
    def __init__(self,encoder,glosses,source_gloss,target_gloss):
        self.encoder,self.glosses=encoder,glosses
        self.source_gloss,self.target_gloss=source_gloss,target_gloss

    def encode(self,sentences):
        result=[]
        for sentence in sentences:
            for prefix,enabled in [('a sketch of a ',self.source_gloss),('a photo of a ',self.target_gloss)]:
                if enabled and sentence.startswith(prefix):
                    word=sentence[len(prefix):-1]
                    gloss=self.glosses[word]
                    if gloss:sentence=sentence[:-1]+', '+gloss+'.'
                    break
            result.append(sentence)
        return self.encoder.encode(result)

class TextGloss(TextTop1):
    def __init__(self,encoder,words,source_rank=32,target_rank=1,posterior_key='posterior_16x30'):
        super().__init__(encoder,words)
        self.encoder=encoder;self.source_rank=source_rank;self.target_rank=target_rank
        self.posterior_key=posterior_key;self.models={}
        nltk.data.path.insert(0,str(Path('/kaggle/working/clip-rank/public-glossary/nltk_data')))
        from nltk.corpus import wordnet as wn
        self.glosses={}
        for word in words:
            senses=wn.synsets(word.lower().replace(' ','_'),pos=wn.NOUN)
            self.glosses[word]=senses[0].definition().split(';')[0] if senses else ''
        self.profiles={'gloss_plain':(False,False),'gloss_source':(True,False),
                       'gloss_target':(False,True),'gloss_both':(True,True)}

    @torch.inference_mode()
    def variants(self,sketches):
        result={}
        for name,(source,target) in self.profiles.items():
            if name not in self.models:
                adapted=GlossEncoder(self.encoder,self.glosses,source,target)
                self.models[name]=TextPosterior(adapted,list(self.words),self.source_rank,self.target_rank)
            result[name]=self.models[name].encode_choice(sketches,self.posterior_key)
        return result
