"""Single target wording selected on seen data; no template averaging."""
import torch
from text_top1 import TextTop1
from text_target_spectral import TextTargetSpectral

class TargetWording:
    def __init__(self,encoder,template):self.encoder,self.template=encoder,template
    def encode(self,sentences):
        prefix='a photo of a '
        return self.encoder.encode([self.template.format(word=s[len(prefix):-1]) if s.startswith(prefix) else s for s in sentences])

class TextOutputWording(TextTop1):
    templates={'output_photo':'a photo of a {word}.','output_object':'{word}.',
               'output_article':'a {word}.','output_image':'an image of a {word}.',
               'output_close':'a close-up photo of a {word}.'}
    def __init__(self,encoder,words,geometry='joint_4x1x2',spectral='spectral_0.25x0.1',target_choice='target_1.0x0.1',**unused):
        super().__init__(encoder,words)
        self.encoder=encoder;self.geometry=geometry;self.spectral=spectral
        self.target_choice=target_choice;self.models={}
    @torch.inference_mode()
    def variants(self,sketches):
        result={}
        for name,template in self.templates.items():
            if name not in self.models:
                self.models[name]=TextTargetSpectral(TargetWording(self.encoder,template),list(self.words),
                    geometry=self.geometry,spectral=self.spectral)
            result[name]=self.models[name].variants(sketches)[self.target_choice]
        return result
