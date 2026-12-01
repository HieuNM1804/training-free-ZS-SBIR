"""One explicit public dictionary definition per source sentence; no averaging."""
import copy,torch
from nltk.corpus import wordnet as wn
from export_index import export_index
from lean_index import LeanPublicIndex
from calibration import transport_bias
from description_index import ATTRIBUTES

@torch.inference_mode()
def build_named_gloss(method,gallery,encoder,configuration,mode):
    assert mode in ['named_definition','named_clause','definition_named']
    choices=method.metadata['coarsening']['decisions']
    c=configuration.retrieval;phrases=[];records=[]
    for row in choices:
        name=row['selected']['text'];head=name.split(' also known as ')[0]
        senses=wn.synsets(head.replace(' ','_'),pos=wn.NOUN)
        gloss=senses[0].definition() if senses else ''
        if mode=='named_clause':gloss=gloss.split(';')[0]
        if not gloss or not gloss.isascii():phrase=name
        elif mode=='definition_named':phrase=gloss+' called '+name
        else:phrase=name+', '+gloss
        records.append({'name':name,'public_gloss':gloss,'phrase':phrase})
        phrases.append(phrase)
    artifact=export_index(method)
    source=encoder.encode([c.source_prompt.format(p) for p in phrases])
    artifact['source']=source.cpu()
    if c.correction_domain=='source':
        scores=gallery@source.T
        if c.correction_kind=='median':
            center=scores.median(0).values;bias=-(center-center.mean())
        else:bias,_=transport_bias(scores,c.correction_temperature)
        artifact['bias']=(c.correction_strength*bias).cpu()
    if artifact['descriptors'] is not None:
        allowed={'shape':list(range(8)),'parts':[0]+list(range(8,20)),
          'view':[0]+list(range(20,24)),'all':list(range(24))}[configuration.description_family]
        sentences=[c.source_prompt.format(p).rstrip('.')+ATTRIBUTES[j]+'.' for p in phrases for j in allowed]
        bank=encoder.encode(sentences).reshape(len(phrases),len(allowed),-1)
        bank[:,0]=source;artifact['descriptors']['source']=bank.flatten(0,1).cpu()
    return LeanPublicIndex(artifact),{'mode':mode,'public_sentences':records,
        'target_labels_in_inference':False,'prompt_averaging':False}
