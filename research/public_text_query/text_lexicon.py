"""A frozen public WordNet noun bank extends semantic sketch-to-text decoding."""
from pathlib import Path
import hashlib,json,os,torch,nltk
from torch.nn.functional import normalize
from text_posterior import TextPosterior
P=Path('/kaggle/working/clip-rank')

def public_words(base):
    nltk.data.path.insert(0,str(P/'public-glossary/nltk_data'))
    from nltk.corpus import wordnet as wn
    domains={'noun.animal','noun.artifact','noun.body','noun.food','noun.plant','noun.object','noun.person'}
    words={w.lower() for w in base}
    for sense in wn.all_synsets('n'):
        if sense.lexname() not in domains or sense.instance_hypernyms():continue
        word=sense.lemmas()[0].name().replace('_',' ').lower()
        if len(word)>2 and len(word.split())<=3 and all(c.isalpha() or c in ' -' for c in word):words.add(word)
    return sorted(words)

def build_bank(encoder,words):
    path=P/'public-lexicon.pt';names=public_words(words)
    signature=hashlib.sha256(json.dumps(names).encode()).hexdigest()
    if path.exists():
        value=torch.load(path,weights_only=True)
        assert value['sha256']==signature and value['words']==names
    else:
        value=dict(words=names,sha256=signature,
            source=encoder.encode(['a sketch of a '+w+'.' for w in names]).cpu(),
            target=encoder.encode(['a photo of a '+w+'.' for w in names]).cpu())
        temp=path.with_suffix('.'+str(os.getpid())+'.tmp');torch.save(value,temp);temp.replace(path)
    return value

class TextLexicon(TextPosterior):
    def __init__(self,encoder,words,source_rank=32,target_rank=1,posterior_key='posterior_16x30'):
        super().__init__(encoder,words,source_rank,target_rank)
        bank=build_bank(encoder,words);self.lexicon_sha256=bank['sha256'];self.lexicon_size=len(bank['words'])
        source=bank['source'].cuda().double();target=bank['target'].cuda().double()
        axes=self.axes[:,:source_rank];source=source-(source@axes)@axes.T
        self.dictionary=normalize(source-(source@self.common_axis)@self.common_axis.T,dim=-1)
        axes=self.target_axes[:,:target_rank]
        self.targets=normalize(target-(target@axes)@axes.T,dim=-1)

    @torch.inference_mode()
    def variants(self,sketches):
        outputs={}
        for count in [4,16,64]:
            for temperature in [10,30,100]:
                name=f'posterior_{count}x{temperature}'
                outputs[name.replace('posterior','lexicon')]=self.encode_choice(sketches,name)
        return outputs
