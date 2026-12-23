"""Seen-selected single source wording, without averaging prompt embeddings."""
import torch
from text_top1 import TextTop1
from text_posterior import TextPosterior

class SourceWording:
    def __init__(self,encoder,template):
        self.encoder=encoder
        self.template=template

    def encode(self,sentences):
        prefix='a sketch of a '
        rewritten=[]
        for text in sentences:
            if text.startswith(prefix):
                word=text[len(prefix):-1]
                text=self.template.format(word=word)
            rewritten.append(text)
        return self.encoder.encode(rewritten)

class TextLanguage(TextTop1):
    templates={
        'language_sketch':'a sketch of a {word}.',
        'language_drawing':'a drawing of a {word}.',
        'language_blackwhite':'a black and white drawing of a {word}.',
        'language_photo':'a photo of a {word}.',
        'language_object':'{word}.',
    }

    def __init__(self,encoder,words,source_rank=32,target_rank=1,posterior_key='posterior_16x30'):
        super().__init__(encoder,words)
        self.encoder=encoder
        self.source_rank=source_rank
        self.target_rank=target_rank
        self.posterior_key=posterior_key
        self.models={}

    @torch.inference_mode()
    def variants(self,sketches):
        outputs={}
        for name,template in self.templates.items():
            if name not in self.models:
                adapter=SourceWording(self.encoder,template)
                self.models[name]=TextPosterior(adapter,list(self.words),self.source_rank,self.target_rank)
            outputs[name]=self.models[name].encode_choice(sketches,self.posterior_key)
        return outputs
