"""Run text-concept MAP on full cached original images in offline Kaggle."""
from pathlib import Path
import argparse, hashlib, json, sys, time
import torch
from retrieval import semantic_consensus, retrieve
from evaluation import evaluate

P = Path('/kaggle/working/clip-rank')
O = P/'text-context-consensus'
sys.path.insert(0, str(P/'contour-occupancy'))
import data

@torch.inference_mode()
def main(args):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    started = time.time()
    classes = json.loads((P/'sketchy/classes.json').read_text())[args.split]
    data.CACHE = P/('tuberlin' if args.split == 'tuberlin' else 'sketchy')
    paths, qlabels, query = data.load('sketch', classes)
    gpaths, glabels, gallery = data.load('photo', classes)
    query, gallery = query[:, 0].cuda(), gallery.cuda()
    banks = torch.load(O/'banks.pt', weights_only=True)
    a = semantic_consensus(query, banks['drawing'].cuda(), 80.)
    b = semantic_consensus(gallery, banks['photo'].cuda(), 100.)
    ap, precision, check = evaluate(a, b, qlabels, glabels, args.split,
        retrieve, data._retrieval_metrics)
    key = args.split
    torch.save({'ap': ap, 'precision': precision, 'query_labels': qlabels, 'gallery_labels': glabels}, O/(key+'.pt'))
    report = dict(vars(args), queries=len(query), gallery=len(gallery), concepts=601,
        mAP=float(ap.mean()*100), precision=float(precision.mean()*100), seconds=time.time()-started,
        original_images_only=True, target_names_used=False, instance_labels_in_scoring=False,
        query_paths_sha256=hashlib.sha256(json.dumps(paths).encode()).hexdigest(),
        gallery_paths_sha256=hashlib.sha256(json.dumps(gpaths).encode()).hexdigest(), **check)
    (O/(key+'.json')).write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', required=True, choices=['sketchy_1','sketchy_2','tuberlin'])
    main(parser.parse_args())
