"""Public lexical frequency filters the text bank independently of test data."""
from pathlib import Path
import torch,nltk
from torch.nn.functional import normalize
from text_refined import TextRefined
P=Path('/kaggle/working/clip-rank')

class TextCommon(TextRefined):
    def __init__(self,encoder,words,**options):
        super().__init__(encoder,words,**options)
        bank=torch.load(P/'public-lexicon.pt',weights_only=True)
        nltk.data.path.insert(0,str(P/'public-glossary/nltk_data'))
        from nltk.corpus import wordnet as wn
        counts={}
        for sense in wn.all_synsets('n'):
            for lemma in sense.lemmas():
                word=lemma.name().replace('_',' ').lower()
                counts[word]=counts.get(word,0)+lemma.count()
        base={w.lower() for w in words};self.subsets={};self.sizes={}
        for minimum in [1,3,10,30,100]:
            ids=[i for i,w in enumerate(bank['words']) if w in base or counts.get(w,0)>=minimum]
            self.subsets[minimum]=torch.tensor(ids,device='cuda')
            self.sizes[str(minimum)]=len(ids)
        source=bank['source'].cuda().double();target=bank['target'].cuda().double()
        source=normalize(source-(source@self.source_axis)@self.source_axis.T,dim=-1)
        source=normalize(source-(source@self.common_axis)@self.common_axis.T,dim=-1)
        self.lexical_source=normalize((source@self.basis)*self.input_scale,dim=-1)
        rank=int(options['geometry'].split('x')[-1]);axes=self.target_axes[:,:rank]
        self.lexical_target=normalize(target-(target@axes)@axes.T,dim=-1)

    @torch.inference_mode()
    def variants(self,sketches):
        raw=normalize(sketches.double(),dim=-1)
        q=normalize(raw-(raw@self.source_axis)@self.source_axis.T,dim=-1)
        semantic=normalize(q-(q@self.common_axis)@self.common_axis.T,dim=-1)
        q=normalize((semantic@self.basis)*self.input_scale,dim=-1);result={}
        for minimum,subset in self.subsets.items():
            scores,positions=(q@self.lexical_source[subset].T).topk(64,dim=-1)
            ids=subset[positions];weights=(30*scores).softmax(-1);rows=[]
            for lo in range(0,len(q),128):
                rows.append((weights[lo:lo+128,:,None]*self.lexical_target[ids[lo:lo+128]]).sum(1))
            text=torch.cat(rows)
            text=normalize(((text@self.output_basis)*self.output_scale)@self.output_basis.T,dim=-1)
            result[f'common_{minimum}']=normalize(text+0.1*semantic,dim=-1).float()
        return result
