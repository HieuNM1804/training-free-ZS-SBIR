import numpy as np
import torch
from torch.nn.functional import normalize

from experiments.word_role_trajectory.controls import comparisons
from experiments.word_role_trajectory.verify import bracket, differences
from tf_sbir.word_role_trajectory import alternatives, evidence


def test_word_contrast_entropy_and_prompt_shift():
    torch.manual_seed(42)
    vectors = torch.randn(7, 26, 12, dtype=torch.double)/40.
    source = normalize(torch.randn(9,12,dtype=torch.double))
    target = normalize(torch.randn(9,12,dtype=torch.double))
    x = vectors.sum(1)
    p = (100*(x @ source.T)).softmax(1)
    w = torch.arange(7)
    odds, rest = alternatives(p, w)
    scores, centered, gap, err = evidence(p, w, vectors, x, x, p, source, target)
    torch.testing.assert_close(rest[w,w], torch.zeros_like(odds))
    assert err < 1e-10
    torch.testing.assert_close(gap.sum(1), odds + scores["alternative_entropy"])
    torch.testing.assert_close(centered.sum(1) + scores["prompt_change"], scores["photo_prompt"])
    torch.testing.assert_close(scores["source_photo_support"], scores["photo_prompt"])


def test_interpolation_exact_for_affine_support():
    word = np.repeat(np.arange(3), 6)
    needed = np.tile([False,True,False,True,False,True],3)
    u = np.arange(len(word), dtype=float)
    mat = np.stack([u, 2*u-word, 3*u+word+needed*4],1)
    for root in (False, True):
        ids = bracket(word, needed, u, root)
        diff = differences(mat, ids, root)
        np.testing.assert_allclose(diff, np.tile([0., 0., 4.], (6,1)))


def test_redraw_and_other_photo_keep_multiplicity():
    q = torch.tensor([0,0,0,1,1])
    g = torch.tensor([0,0,0,1,1])
    src = torch.tensor([0,0,1,3,4])
    x = torch.arange(10.).reshape(-1,1,1)
    out, counts = comparisons(x, len(q), q, g, src, torch.tensor([0,4]), torch.tensor([0,0]))
    torch.testing.assert_close(out[0,:,0], torch.tensor([0.,1.,2.,5.,6.5,6.]))
    assert counts.tolist() == [[1,1,1,1,2,1], [1,0,1,1,1,1]]
