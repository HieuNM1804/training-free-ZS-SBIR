"""Build public text families without opening benchmark sketch, RGB or label files."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json

import torch

from geometry import build_geometry


HERE = Path(__file__).resolve().parent
ROOT = Path("/kaggle/working/clip-rank")
BASE = ROOT/"baseline-k8-sum-branch/package"
LEXICAL = ROOT/"residual-lexical-expansion-v1"
SPLITS = ("sketchy_1","sketchy_2","tuberlin")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load_base(device):
    config = json.loads((BASE/"config.json").read_text())
    assert sha(BASE/"constants.pt") == config["assets"]["constants.pt"]
    tensors = torch.load(BASE/"constants.pt",map_location=device,weights_only=True)
    return SimpleNamespace(**{k:v.double() for k,v in tensors.items() if not k.startswith("rotation_")})


def public_data():
    path = ROOT/"text-retrieval-utility-v1/inputs/words20k.json"
    assert sha(path) == "9f9e92d2baf7a3d3f239b81f3718994c8a4d7c24d0a4552cd940d8b30c573ae9"
    dictionary = LEXICAL/"dictionary.pt"
    assert sha(dictionary) == "11f689a28635092f7e3e1554d6a93f290521e2dce59e214af40ccb9d87dffaf4"
    fine = torch.load(dictionary,map_location="cpu",weights_only=True)["fine"]
    atoms = torch.cat((load_base("cpu").atoms, fine))
    words = json.loads(path.read_text())
    assert len(words) == len(atoms) == 20000
    return words, atoms


if __name__ == "__main__":
    words, atoms = public_data()
    bank, families = build_geometry(atoms.numpy(), words, 601)
    path = HERE/"modifier-bank.pt"
    tmp = path.with_suffix(".partial")
    torch.save(bank, tmp)
    tmp.replace(path)
    (HERE/"families.json").write_text(json.dumps(families))
    ranks = bank["rank"]
    stats = dict(benchmark_inputs_used=False, coarse_words=601, public_words=20000,
                 literal_phrases=sum(map(len,families)), heads_with_any=sum(bool(g) for g in families),
                 heads_with_nonzero_rank=int((ranks>0).sum()), total_directions=int(ranks.sum()), max_rank=int(ranks.max()),
                 dimension=atoms.shape[1], bank_sha256=sha(path), families_sha256=sha(HERE/"families.json"),
                 source_public_bank_sha256=sha(LEXICAL/"dictionary.pt"))
    (HERE/"bank.json").write_text(json.dumps(stats,indent=2))
    print("PUBLIC_BANK",stats,flush=True)
