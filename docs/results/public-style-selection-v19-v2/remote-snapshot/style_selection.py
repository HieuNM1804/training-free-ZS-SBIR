"""Independent frozen CLIP style recognition followed by one source prompt."""
import torch
from export_index import export_index
from lean_index import LeanPublicIndex
from lean_projection import project
from calibration import transport_bias
from description_index import ATTRIBUTES

STYLES=['line drawing','rough sketch','black and white sketch','outline drawing','pencil drawing','hand drawn picture']

class StyleSelection:
 @torch.inference_mode()
 def __init__(self,base,gallery,encoder,configuration):
  c=configuration.retrieval;self.models=[]
  names=[r['selected']['text'] for r in base.metadata['coarsening']['decisions']]
  self.gates={kind:encoder.encode([template.format(s) for s in STYLES]).double() for kind,template in
      [('plain','a {}.'),('image','an image of a {}.'),('object','a {} of an object.')]}
  for style in STYLES:
   artifact=export_index(base);template='a '+style+' of a {}.'
   sentences=[template.format(n) for n in names];source=encoder.encode(sentences)
   artifact['source']=source.cpu()
   if c.correction_domain=='source':
    evidence=gallery@source.T
    if c.correction_kind=='median':
     center=evidence.median(0).values;bias=-(center-center.mean())
    else:bias,_=transport_bias(evidence,c.correction_temperature)
    artifact['bias']=(c.correction_strength*bias).cpu()
   if artifact['descriptors'] is not None:
    allowed={'shape':list(range(8)),'parts':[0]+list(range(8,20))}[configuration.description_family]
    descriptions=[text.rstrip('.')+ATTRIBUTES[j]+'.' for text in sentences for j in allowed]
    bank=encoder.encode(descriptions).reshape(len(names),len(allowed),-1)
    bank[:,0]=source;artifact['descriptors']['source']=bank.flatten(0,1).cpu()
   self.models.append(LeanPublicIndex(artifact))
  self.mode='plain';self.metadata={'styles':STYLES,'one_prompt_per_query':True,'prompt_averaging':False}

 @torch.inference_mode()
 def select(self,query):return project(query,self.gates[self.mode]).argmax(1)

 @torch.inference_mode()
 def score(self,query):
  selected=self.select(query)
  result=query.new_empty((len(query),self.models[0].gallery_size))
  for i,model in enumerate(self.models):
   mask=selected==i
   if mask.any():result[mask]=model.score(query[mask])
  return result
