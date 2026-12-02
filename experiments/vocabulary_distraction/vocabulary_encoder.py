"""Unmodified CLIP tokenizer and one fixed prompt per diagnostic name."""
import hashlib,json,re,torch
from torch.nn.functional import normalize
from tokenizers.models import BPE


def digest(model):
    h=hashlib.sha256()
    for value in model.parameters():h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def canonical(value):return re.sub('[^a-z0-9]','',value.lower())


@torch.inference_mode()
def encode(model,P,names,role):
    vocab=json.loads((P/'vocab.json').read_text())
    merges=[tuple(s.split()) for s in (P/'merges.txt').read_text().splitlines()[1:] if s]
    bpe=BPE(vocab,merges,end_of_word_suffix='</w>')
    ids=torch.zeros(len(names),77,dtype=torch.long)
    for i,name in enumerate(names):
        sentence='a '+role+' of a '+name.lower()+'.'
        parts=re.findall(r"'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\sa-z0-9]+",sentence)
        seq=[49406]+[token.id for part in parts for token in bpe.tokenize(part)]+[49407]
        assert len(seq)<=77;ids[i,:len(seq)]=torch.tensor(seq)
    return torch.cat([normalize(model.encode_text(batch.cuda()).float(),dim=-1) for batch in ids.split(128)])


@torch.inference_mode()
def banks(model,P,B,classes):
    words=json.loads((B/'words.json').read_text())
    raw=torch.load(B/'raw-text-bank.pt',map_location='cuda',weights_only=True)
    lookup={canonical(w):i for i,w in enumerate(words)}
    truth=torch.tensor([lookup.get(canonical(c),-1) for c in classes],device='cuda')
    names=[c.replace('_',' ').replace('-',' ') for c in classes]
    result={};errors={}
    for key,role in [('source','sketch'),('target','photo')]:
        reconstructed=encode(model,P,words,role)
        errors[key]=float((reconstructed-raw[key]).abs().max());assert errors[key]<1e-6
        classbank=encode(model,P,names,role)
        covered=truth>=0;classbank[covered]=raw[key][truth[covered]]
        result[key]=dict(public=normalize(raw[key].double(),dim=-1),classes=normalize(classbank.double(),dim=-1))
    return result,truth,words,errors
