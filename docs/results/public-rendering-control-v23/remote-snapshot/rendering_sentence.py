"""Single source-sentence controls on a fixed public concept index."""
import torch
from export_index import export_index
from lean_index import LeanPublicIndex
from calibration import transport_bias
from description_index import ATTRIBUTES

TEMPLATES=['a black line drawing of a {} on a white background.',
 'a hand drawn sketch of a {} on white paper.',
 'a simple drawing of a {} made with black lines.',
 'a {} drawn in black ink on white paper.',
 'a drawing showing the outline of a {}.',
 'a rough black and white drawing of a {}.',
 'a doodle of a {} on a blank background.',
 'a detailed pencil sketch of a {}.',
 'a simple sketch of a {}.',
 'an illustration of a {} in black and white.']

@torch.inference_mode()
def build_rendering_sentence(base,gallery,encoder,configuration,template):
 names=[r['selected']['text'] for r in base.metadata['coarsening']['decisions']]
 c=configuration.retrieval;artifact=export_index(base)
 sentences=[template.format(name) for name in names];source=encoder.encode(sentences)
 artifact['source']=source.cpu()
 if c.correction_domain=='source':
  evidence=gallery@source.T
  if c.correction_kind=='median':
   center=evidence.median(0).values;bias=-(center-center.mean())
  else:bias,_=transport_bias(evidence,c.correction_temperature)
  artifact['bias']=(c.correction_strength*bias).cpu()
 if artifact['descriptors'] is not None:
  allowed={'shape':list(range(8)),'parts':[0]+list(range(8,20))}[configuration.description_family]
  text=[sentence.rstrip('.')+ATTRIBUTES[j]+'.' for sentence in sentences for j in allowed]
  bank=encoder.encode(text).reshape(len(names),len(allowed),-1);bank[:,0]=source
  artifact['descriptors']['source']=bank.flatten(0,1).cpu()
 return LeanPublicIndex(artifact),{'template':template,'source_sentences':sentences,
   'target_tables_unchanged':True,'tree_internal_sentences_unchanged':True,'prompt_averaging':False}
