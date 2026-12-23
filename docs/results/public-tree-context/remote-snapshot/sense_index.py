"""Public lexical alternatives built only from index words and WordNet."""
import unicodedata,torch
from nltk.corpus import wordnet as wn
from hypotheses import maximum_text_evidence

def lexical_candidates(words,mode):
 texts=[];owners=[]
 for i,word in enumerate(words):
  senses=wn.synsets(word.replace(' ','_'),pos=wn.NOUN)
  phrases=[word]
  if mode=='first':senses=senses[:1]
  if mode=='multi':senses=senses[:3]
  if mode!='bare':
   phrases += [word+', '+s.definition().split(';')[0] for s in senses]
  for phrase in dict.fromkeys(phrases):
   phrase=unicodedata.normalize('NFKC',phrase).encode('ascii','ignore').decode()
   texts.append(phrase);owners.append(i)
 return texts,owners

@torch.inference_mode()
def project(query,source):
 out=[]
 for part in query.split(128):
  block=torch.zeros((128,part.shape[1]),dtype=torch.float64,device=part.device);block[:len(part)]=part.double()
  out.append((block@source.double().T)[:len(part)].float())
 return torch.cat(out)

class LexicalQueryIndex:
 @torch.inference_mode()
 def __init__(self,gallery,words,encoder,mode,bias,source_prefix='a line drawing of a '):
  phrases,owners=lexical_candidates(words,mode)
  self.source_text=[source_prefix+s+'.' for s in phrases]
  self.target_text=['a photo of the '+s+'.' for s in phrases]
  self.source=encoder.encode(self.source_text);self.target=encoder.encode(self.target_text)
  self.bias=bias[torch.tensor(owners,device=bias.device)]
  logits=100*(gallery@self.target.T)
  self.evidence=logits-torch.logsumexp(logits,dim=1,keepdim=True)
 @torch.inference_mode()
 def score(self,query,k=4,prior=1.):
  return maximum_text_evidence(project(query,self.source)+self.bias,self.evidence,min(k,len(self.source)),prior)
