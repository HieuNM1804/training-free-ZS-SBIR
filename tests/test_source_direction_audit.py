import torch

from tf_sbir.source_direction_audit import membership, measure, METHODS


def test_inclusion_withheld_source_against_enumeration():
    torch.manual_seed(42)
    source = torch.tensor([0, 0, 2, 2, 2, 3, 3, 4])
    scores = torch.randint(0, 3, (len(source), 7)).float()
    for k in (1, 2, 6):
        inc, valid = membership(scores, source, k)
        assert valid.tolist()==[True]*7+[False]
        assert not inc[:, -1].any() and not inc[:, :, -1].any()
        for i in range(7):
            for j in range(7):
                if source[i]==source[j]:
                    assert not inc[:, i, j].any()
                    continue
                eligible = torch.arange(7)!=source[i]
                cut = scores[:, eligible].topk(k).values[:, -1:]
                need = k-((scores>cut)&eligible).sum(1)
                group = ((scores==cut)&eligible).sum(1)
                prob = ((scores[:, source[j]]>cut[:, 0]).double()
                        +(scores[:, source[j]]==cut[:, 0])*need.double()/group)
                same = source==source[i]
                same[i] = False
                direct = torch.stack((torch.tensor(1.), prob[source!=source[i]].mean(),
                                      prob[same].mean(), prob[i]))
                torch.testing.assert_close(inc[:, i, j], direct, rtol=1e-11, atol=1e-12)


def test_no_photo_only_signal_under_symmetry():
    source = torch.tensor([0, 0, 2, 2, 2, 3, 3, 4, 4])
    fixed = torch.arange(6, dtype=torch.double)[None].expand(len(source), -1)
    n, values, _ = measure(fixed, [fixed]*len(METHODS), source, 2)
    win, even, odd, assign, both, reverse, shared = (values/n[..., None, None]).unbind(-1)
    torch.testing.assert_close(win, even+odd)
    torch.testing.assert_close(assign, even)
    assert torch.allclose(even, torch.full_like(even, .5))
    assert (odd[:, -1]<0).all()
    assert (shared==1).all() or torch.allclose(shared, torch.ones_like(shared))
    assert not both.any() and not reverse.any()
    assert abs(n[1, 0]-12)<1e-10
