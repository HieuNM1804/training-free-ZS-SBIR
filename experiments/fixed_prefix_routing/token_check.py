"""Independent comparison to the installed OpenCLIP ViT-B/32 tokenizer, with no image access."""

from pathlib import Path
from importlib.util import find_spec, module_from_spec, spec_from_file_location

from experiments.fixed_prefix_routing.verify import ROOT, SOURCE, read, sha


def check():
    mpath = find_spec("open_clip").origin
    path = Path(mpath).with_name("tokenizer.py")
    spec = spec_from_file_location("clip_tokenizer",path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    impl = module.SimpleTokenizer()
    prescribed = read(SOURCE/"tokens.json")
    recorded = read(SOURCE/"forensic.json")
    assert sha(path.with_name("bpe_simple_vocab_16e6.txt.gz"))==prescribed["bpe"]
    names = read(ROOT/"baselines/text601_k8_sum/words.json")
    pairs = [(prescribed["prompts"],prescribed["ids"]),
             (("a sketch of a {}.","a photo of a {}."),recorded["other"]["indefinite"])]
    for prompts,ids in pairs:
        for pattern,table in zip(prompts,ids,strict=True):
            full = impl([pattern.format(s) for s in names]).tolist()
            assert len(full)==len(table)==601
            assert all(v==row+[0]*(77-len(row)) for v,row in zip(full,table,strict=True))
            print(pattern,"601/601")
    print("tokenizer sha256",sha(path))


if __name__=="__main__":
    check()
