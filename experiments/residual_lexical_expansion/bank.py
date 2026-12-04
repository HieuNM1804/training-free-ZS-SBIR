"""Extend only the public text dictionary using the locked 601-word baseline geometry."""
from pathlib import Path
import hashlib
import json
import sys

import torch
from torch.nn.functional import normalize

HERE=Path(__file__).resolve().parent
ROOT=Path('/kaggle/working/clip-rank')
sys.path[:0]=[str(ROOT/'noun-role-contrast-v1'),str(ROOT/'text-retrieval-utility-v1')]
import reference_query as reference
from run import load_assets
from caption_encoder import CaptionEncoder,digest
from public_tasks import source_geometry


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    word_file=ROOT/'text-retrieval-utility-v1/inputs/words20k.json'
    assert sha(word_file)=='9f9e92d2baf7a3d3f239b81f3718994c8a4d7c24d0a4552cd940d8b30c573ae9'
    words=json.loads(word_file.read_text())
    base,coarse,_,model,fingerprint=load_assets()
    assert words[:601]==coarse and len(set(words))==len(words)==20000
    enc=CaptionEncoder(model)
    raw=torch.load(reference.B/'raw-text-bank.pt',map_location='cuda',weights_only=True)
    native_s=enc.encode([f'a sketch of a {w}.' for w in words],batch_size=192).cuda().double()
    native_p=enc.encode([f'a photo of a {w}.' for w in words],batch_size=192).cuda().double()
    _,_,vh=torch.linalg.svd(raw['target'].double(),full_matrices=False)
    modes=vh[:2].T
    source=source_geometry(native_s,base)
    target=normalize(native_p-(native_p@modes)@modes.T,dim=-1)
    error=max(float((source[:601]-base.atoms).abs().max()),float((target[:601]-base.target).abs().max()))
    assert error<2e-5 and enc.truncated==0 and digest(model)==fingerprint
    f=HERE/'dictionary.pt'
    temp=f.with_suffix('.partial')
    torch.save(dict(fine=source[601:].cpu(),target=torch.cat((base.target,target[601:])).cpu()),temp)
    temp.replace(f)
    out=dict(sha256=sha(f),words_sha256=sha(word_file),words=20000,anchors=601,
             checkpoint=fingerprint,coarse_reencode_max_error=error,training=False,
             benchmark_data_used=False,templates=['a sketch of a {name}.','a photo of a {name}.'])
    (HERE/'dictionary.json').write_text(json.dumps(out,indent=2))
    print('DICTIONARY_READY',json.dumps(out),flush=True)


if __name__=='__main__':
    main()
