"""Illustrative, label-assisted failure inspection; never supplies inference assets."""
from pathlib import Path
import hashlib, json, os, sys, textwrap, zipfile
import torch
from torch.nn.functional import normalize
from PIL import Image, ImageDraw, ImageFont

P = Path('/kaggle/working/clip-rank')
B = P / 'baseline-k8-sum-branch/package'
O = P / 'failure-cases-v1'
sys.path[:0] = [str(B), str(P / 'semantic-bottleneck-v1/source-666')]
os.environ['SBIR_DATA_ROOT'] = str(P)
from original_data import load_split
from native_posterior import NativePosterior


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    O.mkdir(exist_ok=True)
    words = json.loads((B / 'words.json').read_text())
    raw = torch.load(B / 'raw-text-bank.pt', weights_only=True, map_location='cuda')
    source = normalize(raw['source'].float(), dim=-1)
    method = NativePosterior(torch.load(B / 'constants.pt', weights_only=True, map_location='cuda'), source, 100.)
    font = ImageFont.load_default(size=14)
    reports = []
    for split in ['sketchy_1', 'sketchy_2', 'tuberlin']:
        q, g, ql, gl, coverage = load_split(split)
        saved = torch.load(P / 'semantic-bottleneck-v1' / (split + '-ap.pt'), weights_only=True)
        ids = saved['indices']; q = q[ids]; ql = ql[ids]
        groups = saved['groups']; paths = saved['paths']
        classes = json.loads((P / 'sketchy/classes.json').read_text())[split]
        root = P / ('tuberlin' if split == 'tuberlin' else 'sketchy')
        photo_paths = []
        for shard in range(4):
            names, _, _ = torch.load(root / ('tu-photo-' + str(shard) + '.pt'), weights_only=True)
            photo_paths.extend(n for n in names if Path(n).parent.name in classes)
        assert len(photo_paths) == len(g)
        assert torch.equal(gl, torch.tensor([classes.index(Path(n).parent.name) for n in photo_paths]))
        # Within each prespecified group, take first path hashes, at most one per class.
        selected = []
        for group, count in [('covered_missing_top8', 3), ('covered_ranks2_8', 2), ('covered_top1', 1)]:
            seen = set()
            for i in torch.where(groups[group])[0].tolist():
                category = classes[int(ql[i])]
                if category not in seen:
                    selected.append((group, i)); seen.add(category)
                    if len(seen) == count: break
        s = torch.tensor([i for _, i in selected], device='cuda')
        scores = normalize(q[s], dim=-1) @ source.T
        vals, top = scores.topk(8, dim=-1)
        ranks = (method(q[s]) @ g.T).topk(3, dim=-1).indices.cpu()
        canvas = Image.new('RGB', (1120, 300 * len(selected)), 'white')
        draw = ImageDraw.Draw(canvas)
        rows = []
        for row, (group, i) in enumerate(selected):
            truth = classes[int(ql[i])]
            entry = dict(group=group, path=paths[i], true_category=truth,
                         concepts=[words[j] for j in top[row].tolist()],
                         concept_cosines=vals[row].tolist(),
                         ap=float(saved['results']['native_posterior']['ap'][i]),
                         gallery_paths=[photo_paths[j] for j in ranks[row].tolist()])
            rows.append(entry)
            y = 300 * row
            draw.text((5, y + 2), group + ' | label=' + truth + ' | AP=' + format(entry['ap'], '.3f'), fill='black', font=font)
            for line, text in enumerate(textwrap.wrap('top8: ' + ', '.join(entry['concepts']), width=130)):
                draw.text((5, y + 20 + 17 * line), text, fill='black', font=font)
            for column, path in enumerate([paths[i]] + entry['gallery_paths']):
                with Image.open(path) as im:
                    im = im.convert('RGB'); im.thumbnail((220, 220))
                    canvas.paste(im, (column * 280 + 15, y + 65))
                label = 'sketch' if column == 0 else Path(path).parent.name
                draw.text((column * 280 + 5, y + 282), label, fill='black', font=font)
        canvas.save(O / (split + '.jpg'), quality=90)
        report = dict(split=split, diagnostic_only=True, selection='First hash-ordered example per class within prespecified error groups',
                      uses_labels=True, feeds_inference=False, coverage=coverage, examples=rows)
        (O / (split + '.json')).write_text(json.dumps(report, indent=2))
        reports.append(report)
        print('CASES', split, len(rows), flush=True)
    with zipfile.ZipFile(P / 'failure-cases-v1.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for f in O.iterdir(): z.write(f, f.name)
    print('COMPLETE', str(P / 'failure-cases-v1.zip'), flush=True)


main()
