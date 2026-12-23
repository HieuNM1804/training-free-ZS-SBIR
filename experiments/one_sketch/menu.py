"""P08: fixed templates, plain CLIP BPE, no dataset access."""
import torch as t
from torch.nn.functional import normalize
from experiments.ext1_pair_replay.refine_descriptor import support
from experiments.ext1_pair_replay.role_zsingle import prompts

SUFFIX = {
 'short': ('.',[269]),
 'shape': (', showing the outline, proportions and arrangement of its parts.',[267,3649,518,26894,267,39391,537,23822,539,902,5149,269]),
 'plain': (', as it appears in this particular image shown right here.',[267,601,585,8743,530,589,14098,2867,8506,1155,763,269]),
 'ink': (', drawn in black lines on a white background.',[267,8893,530,1449,3418,525,320,1579,5994,269]),
 'light': (', with the whole subject visible in natural light.',[267,593,518,2954,10300,8626,530,3288,1395,269]),
}
Q=['short','shape','plain','ink']
P=['short','shape','plain','light']
PAIRS=[(q,p) for q in Q for p in P]

def tables(role, key):
    rows, _, extra=support()
    native=prompts()[role]
    pub=t.zeros((601,77),dtype=t.long)
    end=t.tensor([*SUFFIX[key][1],49407])
    import json
    from pathlib import Path
    bank=json.loads(Path(__file__).with_name('word_banks.json').read_bytes())[role]
    assert bank['short']==rows[role]
    for i,row in enumerate(bank[key]):
        pub[i,:len(row)]=t.tensor(row)
    native[:,6:6+len(end)]=end
    return pub,native,extra


def encode(model, tokens):
    # Causal text attention: discard only padding AFTER the last EOT.
    n=int(tokens.argmax(1).max())+1
    blocks=list(model.transformer.resblocks)
    masks=[b.attn_mask for b in blocks]
    ref=normalize(model.encode_text(tokens[:128].cuda()).float(),dim=-1)
    parts=[]
    try:
        for b,mask in zip(blocks,masks): b.attn_mask=mask[:n,:n]
        for chunk in tokens[:,:n].split(128):
            ids=chunk.cuda()
            x=model.token_embedding(ids)+model.positional_embedding[:n]
            x=model.transformer(x.transpose(0,1)).transpose(0,1)
            h=model.ln_final(x)[t.arange(len(ids),device=x.device),ids.argmax(-1)]
            parts.append(h@model.text_projection)
    finally:
        for b,mask in zip(blocks,masks): b.attn_mask=mask
    v=normalize(t.cat(parts),dim=-1)
    err=(v[:128]-ref).abs().max().item()
    assert err<1e-5,err
    return v,err
