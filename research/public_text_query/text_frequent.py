"""All common public noun lemmas, without benchmark-specific vocabulary filters."""
import json,hashlib,os,torch
from torch.nn.functional import normalize
from text_entropy import TextEntropy

class TextFrequent(TextEntropy):
    def __init__(self,encoder,words,**options):
        super().__init__(encoder,words,**options)
        from text_common import P
        from nltk.corpus import wordnet as wn
        domains={'noun.animal','noun.artifact','noun.body','noun.food','noun.plant','noun.object','noun.person'}
        counts={};base={w.lower() for w in words}
        for sense in wn.all_synsets('n'):
            if sense.lexname() not in domains or sense.instance_hypernyms():continue
            for lemma in sense.lemmas():
                word=lemma.name().replace('_',' ').lower()
                if len(word)>2 and len(word.split())<=3 and all(c.isalpha() or c in ' -' for c in word):
                    counts[word]=counts.get(word,0)+lemma.count()
        names=sorted(base|{w for w,c in counts.items() if c>=3})
        signature=hashlib.sha256(json.dumps(names).encode()).hexdigest()
        path=P/'public-frequent-lexicon.pt'
        if path.exists():
            bank=torch.load(path,weights_only=True);assert bank['sha256']==signature
        else:
            bank=dict(words=names,sha256=signature,source=encoder.encode(['a sketch of a '+w+'.' for w in names]).cpu(),target=encoder.encode(['a photo of a '+w+'.' for w in names]).cpu())
            temp=path.with_suffix('.'+str(os.getpid())+'.tmp');torch.save(bank,temp);temp.replace(path)
        domain,common,basis,scale,_=self.input_geometry
        source=bank['source'].cuda().double();target=bank['target'].cuda().double()
        source=normalize(source-(source@domain)@domain.T,dim=-1)
        source=normalize(source-(source@common)@common.T,dim=-1)
        self.atoms=normalize((source@basis)*scale,dim=-1)
        axes=self.target_axes[:,:2];self.targets=normalize(target-(target@axes)@axes.T,dim=-1)
        self.candidates={v:torch.tensor([i for i,w in enumerate(names) if w in base or counts.get(w,0)>=v],device='cuda') for v in [3,10,30,100]}
        self.lexicon_sha256=signature;self.lexicon_size=len(names)

    @torch.inference_mode()
    def variants(self,sketches):
        domain,common,basis,scale,_=self.input_geometry
        q=normalize(sketches.double(),dim=-1);q=normalize(q-(q@domain)@domain.T,dim=-1)
        semantic=normalize(q-(q@common)@common.T,dim=-1)
        q=normalize((semantic@basis)*scale,dim=-1);_,basis,scale=self.output_geometry;result={}
        for minimum,subset in self.candidates.items():
            scores,positions=(q@self.atoms[subset].T).topk(32,dim=-1)
            ids=subset[positions];weights=(30*scores).softmax(-1);rows=[]
            for lo in range(0,len(q),128):rows.append((weights[lo:lo+128,:,None]*self.targets[ids[lo:lo+128]]).sum(1))
            text=torch.cat(rows);text=normalize(((text@basis)*scale)@basis.T,dim=-1)
            result[f'frequent_{minimum}']=normalize(text+0.1*semantic,dim=-1).float()
        return result
