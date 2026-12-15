"""Diagnostic tokens for recovering archived files only. Never used for retrieval."""

import json
from importlib.util import find_spec
from pathlib import Path

from experiments.fixed_prefix_routing.tokenize_bank import encoder, ROOT


def make():
    w = json.loads((ROOT/"baselines/text601_k8_sum/words.json").read_bytes())
    enc = encoder(Path(find_spec("open_clip").origin).parent/"bpe_simple_vocab_16e6.txt.gz")
    def rows(pair):
        return [[enc(t.format(s)) for s in w] for t in pair]
    historical = ("a sketch of the {}.","a photo of a {}.")
    controls = dict(without_period=("a drawing of a {}","a photo of the {}"),
                    bare=("{}","{}"),indefinite=("a sketch of a {}.","a photo of a {}."),
                    definite=("a drawing of the {}.","a photo of the {}."))
    return dict(template=historical,rows=len(w),ids=rows(historical),other={k:rows(v) for k,v in controls.items()})


if __name__=="__main__":
    f = Path(__file__).with_name("forensic.json")
    f.write_bytes((json.dumps(make(),separators=(",",":"))+"\n").encode())
