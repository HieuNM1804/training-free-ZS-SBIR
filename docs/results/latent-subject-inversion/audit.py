"""Retrospective checks of channel realizability and semantic identity."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import one_hot
from run import BASE, OUT, load, visual_populations, hashlib
from latent_subject_inversion import invert_channels

@torch.inference_mode()
def main(split):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    classes = json.loads((BASE / 'classes.json').read_text())[split]
    gallery, _, labels, ids = load('photo', classes)
    sketch, flipped, targets, _ = load('sketch', classes)
    drawing, photo = [torch.load(BASE / f'{n}.pt', weights_only=True).cuda() for n in ('drawing','photo')]
    observations = ((100*(sketch@drawing.T)).softmax(1).double() +
                    (100*(flipped@drawing.T)).softmax(1).double()) / 2
    readings = (100*(gallery@photo.T)).double().softmax(1)
    folds = np.array([hashlib.sha256(f'42/gallery-image/{i}'.encode()).digest()[0] & 1 for i in ids])
    output = []
    for held in (0,1):
        reference = np.flatnonzero(folds != held)
        columns = np.flatnonzero(folds == held)
        _, membership = visual_populations(gallery[reference],128,np.random.SeedSequence([42,128,held]))
        sizes = membership.sum(1)
        prior = sizes / sizes.sum()
        channel = (membership @ readings[reference]) / sizes[:,None]
        # Labels enter the following diagnostic class summary only after the channel is fixed.
        composition = membership @ one_hot(labels[reference].cuda(),len(classes)).double() / sizes[:,None]
        singular = torch.linalg.svdvals(channel)
        for role, observed, truth in [('held_photo',readings[columns],labels[columns]),
                                     ('sketch',observations,targets)]:
            states, trace = invert_channels([observed],[channel],prior,(1,128))
            agreement = (observed@channel.T)*prior
            agreement /= agreement.sum(1,keepdim=True)
            summary = {}
            for name, mixture in [('agreement',agreement),('inverse_1',states[1]),('inverse_128',states[128])]:
                predicted = mixture@composition
                divergence = (observed*(observed.clamp_min(1e-20).log()-(mixture@channel).clamp_min(1e-20).log())).sum(1)
                summary[name] = dict(accuracy_percent=float(predicted.argmax(1).eq(truth.cuda()).double().mean()*100),
                                     mean_kl=float(divergence.mean()),median_kl=float(divergence.median()))
            output.append(dict(fold=held,role=role,count=len(observed),summary=summary,
                               channel_condition=float(singular[0]/singular[-1]),objective=trace))
        del membership
    result=dict(split=split,diagnostic_only=True,label_use='Retrospective population class composition and scoring',rows=output)
    (OUT/f'audit-{split}.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)

if __name__=='__main__':main(sys.argv[1])
