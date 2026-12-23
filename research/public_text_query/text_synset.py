"""One representative per public semantic group, selected per sketch."""
import torch,nltk
from torch.nn.functional import normalize
from text_common_refined import TextCommonRefined

class TextSynset(TextCommonRefined):
    def __init__(self,encoder,words,**options):
        super().__init__(encoder,words,**options)
        from text_common import P
        bank=torch.load(P/'public-lexicon.pt',weights_only=True)
        names=[bank['words'][i] for i in self.subset.cpu().tolist()]
        from nltk.corpus import wordnet as wn
        self.groups={}
        for mode in ['identity','sense','parent']:
            keys=[]
            for name in names:
                senses=wn.synsets(name.replace(' ','_'),pos=wn.NOUN)
                key=name
                if senses and mode!='identity':
                    sense=senses[0];key=sense.name()
                    if mode=='parent' and sense.hypernyms():key=sorted(s.name() for s in sense.hypernyms())[0]
                keys.append(key)
            unique={key:i for i,key in enumerate(sorted(set(keys)))}
            self.groups[mode]=(torch.tensor([unique[key] for key in keys],device='cuda'),len(unique))

    @torch.inference_mode()
    def variants(self,sketches):
        q=normalize(sketches.double(),dim=-1)
        q=normalize(q-(q@self.source_axis)@self.source_axis.T,dim=-1)
        semantic=normalize(q-(q@self.common_axis)@self.common_axis.T,dim=-1)
        q=normalize((semantic@self.basis)*self.input_scale,dim=-1)
        logits=q@self.lexical_source[self.subset].T;result={}
        indices=torch.arange(logits.shape[1],device=q.device).expand(len(q),-1)
        for mode,(groups,count) in self.groups.items():
            membership=groups.expand(len(q),-1)
            maxima=torch.full((len(q),count),-torch.inf,device=q.device,dtype=q.dtype)
            maxima.scatter_reduce_(1,membership,logits,reduce='amax',include_self=True)
            candidate=torch.where(logits==maxima.gather(1,membership),indices,logits.shape[1])
            chosen=torch.full((len(q),count),logits.shape[1],device=q.device,dtype=torch.long)
            chosen.scatter_reduce_(1,membership,candidate,reduce='amin',include_self=True)
            masked=logits.masked_fill(indices!=chosen.gather(1,membership),-torch.inf)
            scores,positions=masked.topk(32,dim=-1);weights=(30*scores).softmax(-1)
            ids=self.subset[positions];rows=[]
            for lo in range(0,len(q),128):rows.append((weights[lo:lo+128,:,None]*self.lexical_target[ids[lo:lo+128]]).sum(1))
            text=torch.cat(rows);text=normalize(((text@self.output_basis)*self.output_scale)@self.output_basis.T,dim=-1)
            result['synset_'+mode]=normalize(text+0.1*semantic,dim=-1).float()
        return result
