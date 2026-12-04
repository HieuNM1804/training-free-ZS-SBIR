"""Construct frozen proxy retrieval tasks using only fixed public names and captions."""
from pathlib import Path
import hashlib
import json
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
ROOT = Path('/kaggle/working/clip-rank')
sys.path.insert(0, str(ROOT / 'noun-role-contrast-v1'))
import reference_query as reference
from caption_encoder import CaptionEncoder, digest
from run import load_assets
from public_tasks import public_documents, singleton_tasks, source_geometry, text_atoms

CAPTION_SHA = 'a8fa68837271d85f746455ff1830ac63f09f3b6368fb3c52280b251eb0da3d9c'
NAMES_SHA = '9f9e92d2baf7a3d3f239b81f3718994c8a4d7c24d0a4552cd940d8b30c573ae9'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = time.monotonic()
    inputs = HERE / 'inputs'
    assert sha(inputs/'captions.json') == CAPTION_SHA == json.loads((inputs/'corpus.json').read_text())['captions_sha256']
    assert sha(inputs/'words20k.json') == NAMES_SHA
    captions = json.loads((inputs/'captions.json').read_text())
    words = json.loads((inputs/'words20k.json').read_text())
    base, nouns, _, model, fingerprint = load_assets()
    assert len(captions) == 100_000 and len(words) == 20_000 and words[:601] == nouns
    encoder = CaptionEncoder(model)
    rows, terms, counts, positions, dropped = public_documents(captions, words, len(nouns), encoder.tokenizer)
    print('PUBLIC_TASK_COUNTS', len(rows),len(terms),int(counts.max()),flush=True)
    docs = encoder.encode([captions[i] for i in rows], batch_size=192).cuda()
    qualified = [words[t] for t in terms.tolist()]
    raw = encoder.encode([f'a sketch of a {name}.' for name in nouns + qualified], batch_size=192).cuda()
    transformed = source_geometry(raw, base)
    replay = float((transformed[:601] - base.atoms).abs().max())
    assert replay < 2e-5 and not encoder.truncated, (replay,encoder.truncated)
    counts, positions = counts.cuda(), positions.cuda()
    task_ap, positives = singleton_tasks(text_atoms(base), docs, positions, counts)
    file = HERE/'public-tasks.pt'
    tmp = file.with_suffix('.partial')
    torch.save(dict(caption_ids=torch.tensor(rows), captions=docs.cpu(), terms=terms, counts=counts.cpu(),
                    positions=positions.cpu(), singleton_AP=task_ap.cpu(), positive_means=positives.cpu(),
                    fine_source=transformed[601:].cpu()), tmp)
    tmp.replace(file)
    assert digest(model) == fingerprint
    report = dict(caption_source_sha256=CAPTION_SHA, public_names_sha256=NAMES_SHA,
                  checkpoint_sha256=fingerprint, source_geometry_error=replay, benchmark_data_used=False,
                  caption_count=len(rows), retained_fine_terms=len(terms), omitted=dropped,
                  term_df_max=int(counts.max()), singleton_mention_terms=int((counts==1).sum()),
                  public_tasks_sha256=sha(file), seconds=time.monotonic()-start)
    (HERE/'construction.json').write_text(json.dumps(report, indent=2))
    print('READY',json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
