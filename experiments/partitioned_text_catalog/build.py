"""Encode a fixed public catalog using the original OpenAI ViT-B/32 text tower."""
from pathlib import Path
import hashlib
import json

import torch
from torch.nn.functional import normalize

import reference_query as reference
from native_clip import build_model
from caption_encoder import CaptionEncoder, digest

OUT = Path(__file__).resolve().parent
CHECKPOINT = Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    vocab = OUT / 'words20k.json'
    provenance = json.loads((OUT / 'vocabulary-provenance.json').read_text())
    assert sha(vocab) == provenance['vocabulary_sha256']
    words = json.loads(vocab.read_text())
    base = json.loads((reference.B / 'words.json').read_text())
    assert words[:601] == base and len(words) == len(set(words)) == 20000
    config = json.loads((reference.B / 'config.json').read_text())
    base_bank = reference.B / 'raw-text-bank.pt'
    assert sha(base_bank) == config['assets']['raw-text-bank.pt']
    raw = torch.load(base_bank, weights_only=True, map_location='cpu')
    checkpoint = torch.jit.load(str(CHECKPOINT), map_location='cpu')
    model = build_model(checkpoint.state_dict()).float().cuda().eval().requires_grad_(False)
    scale = float(checkpoint.state_dict()['logit_scale'].double().exp())
    del checkpoint
    assert digest(model) == config['clip_parameter_sha256']
    encoder = CaptionEncoder(model)
    text = {}
    replay = {}
    for side, template in [('source', 'a sketch of a {}.'), ('target', 'a photo of a {}.')]:
        encoded = encoder.encode([template.format(word) for word in words])
        error = float((encoded[:601] - raw[side]).abs().max())
        assert error < 1e-6, (side, error)
        replay[side] = error
        encoded[:601] = raw[side]
        text[side] = normalize(encoded.double(), dim=-1)
    assert digest(model) == config['clip_parameter_sha256'] and encoder.truncated == 0
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    # Each public concept belongs to its nearest original photo-text prototype.
    anchors = text['target'][:601].cuda()
    assignments = torch.cat([(piece.cuda() @ anchors.T).argmax(1).cpu() for piece in text['target'].split(1024)])
    assert torch.equal(assignments[:601], torch.arange(601))
    counts = torch.bincount(assignments, minlength=601)
    filename = OUT / 'text_bank.pt'
    torch.save(dict(**text, assignments=assignments, photo_scale=scale), filename)
    report = dict(text_bank_sha256=sha(filename), vocabulary_sha256=sha(vocab), words=len(words), anchor_size=601,
                  anchor_counts=counts.tolist(), text_replay_error=replay, checkpoint_parameter_sha256=config['clip_parameter_sha256'],
                  input_from_fixed_public_catalog=True, training=False, gradients=False, images_accessed=False)
    (OUT / 'construction.json').write_text(json.dumps(report, indent=2))
    print('ENCODED', len(words), replay, int(counts.max()), report['text_bank_sha256'], flush=True)


if __name__ == '__main__':
    main()
