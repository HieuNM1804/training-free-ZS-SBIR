"""Ext-1 only. Run locally on the archived AP attributions, no model or GPU required."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT/"docs/results/ext1-visual-error-audit/results"
LABELS = ("photo wrong, redraw wrong", "photo correct, redraw wrong", "both correct",
          "photo wrong, redraw correct", "no redraw")


def one_query(rank, positive, photo_rank, redraw_ranks):
    """Transparent CPU version for one query. All ranks are one-based in gallery ID order."""
    loss = np.zeros(5)
    for p in np.flatnonzero(positive):
        bad = (~positive) & (rank < rank[p])
        weight = 1.0 / (positive.sum() * rank[p])
        if not len(redraw_ranks):
            loss[4] += weight * bad.sum()
            continue
        photo_ok = photo_rank[bad] > photo_rank[p]
        for other in redraw_ranks:
            redraw_ok = other[bad] > other[p]
            bins = np.where(redraw_ok, np.where(photo_ok, 2, 3), photo_ok.astype(int))
            loss[:4] += np.bincount(bins, minlength=4) * (weight / len(redraw_ranks))
    return loss


def summary(mode):
    with np.load(DIR/(mode+".npz")) as a:
        ap,labels,loss = a["ap_p"][:,0],a["class_id"],a["loss"].sum(1)
        assert ap.size == 14179 and a["photo_class"].size == 17100 and len(np.unique(labels)) == 25
        np.testing.assert_allclose(loss.sum(1),1-ap,atol=1e-6,rtol=0)
        rng = np.random.default_rng(42)
        counts = np.bincount(labels)
        draws = rng.multinomial(len(counts),np.ones(len(counts))/len(counts),size=5000)
        amounts = np.zeros((len(counts),len(LABELS)))
        np.add.at(amounts,labels,100*loss)
        sampled = (draws@amounts)/(draws@counts)[:,None]
        print(mode,"mAP",100*ap.mean(dtype=float),"loss",100*loss.sum(1).mean())
        for k in np.argsort(-loss.mean(0)):
            print(LABELS[k],round(100*loss[:,k].mean(),4),"points",
                  round(100*loss[:,k].sum()/loss.sum(),3),"% | 95% CI (points)",np.quantile(sampled[:,k],[.025,.975]).round(4))


if __name__=="__main__":
    summary("zero")
    summary("recorded")
