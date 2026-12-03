"""Compare frozen visual directions in the tangent spaces defined by paired text."""
from dataclasses import dataclass

import torch
from torch.nn.functional import normalize


@dataclass
class TextTangent:
    source: torch.Tensor
    target: torch.Tensor
    center: torch.Tensor
    shift: torch.Tensor
    half_cos: torch.Tensor
    half_sin: torch.Tensor
    pooled_shift: torch.Tensor

    @classmethod
    def from_text(cls, source, target):
        assert source.shape == target.shape and source.ndim == 2
        center = normalize(source + target, dim=-1)
        shift = normalize(source - target, dim=-1)
        half_cos = (source + target).norm(dim=-1) / 2
        half_sin = (source - target).norm(dim=-1) / 2
        pooled_shift = normalize((source - target).mean(0), dim=0)
        assert (half_cos > 1e-8).all()
        assert float((center * shift).sum(-1).abs().max()) < 1e-12
        assert float((half_cos.square() + half_sin.square() - 1).abs().max()) < 1e-12
        return cls(source, target, center, shift, half_cos, half_sin, pooled_shift)

    def scores(self, sketch, photos, weights):
        """Return one score per pair, with sketch weights shared by all its photos."""
        raw = (sketch[:, None] * photos).sum(-1)
        qmid = (sketch @ self.center.T)[:, None]
        qshift = (sketch @ self.shift.T)[:, None]
        pmid = photos @ self.center.T
        pshift = photos @ self.shift.T
        plane = raw[:, :, None] - qmid * pmid - qshift * pshift
        c, s = self.half_cos, self.half_sin

        def cosine(numerator, q_removed, p_removed):
            norm = ((1 - q_removed).clamp_min(0) * (1 - p_removed).clamp_min(0)).sqrt()
            return (numerator / norm.clamp_min(1e-12)).clamp(-1, 1)

        def average(values):
            return (values * weights[:, None]).sum(-1)

        def tangent_numerator(direction):
            q_tangent = c * qshift - direction * s * qmid
            p_tangent = c * pshift + direction * s * pmid
            return plane + q_tangent * p_tangent

        qspot = (sketch @ self.pooled_shift)[:, None]
        pspot = photos @ self.pooled_shift
        shared = cosine(raw[:, :, None] - qmid * pmid, qmid.square(), pmid.square())
        complement = cosine(plane, qmid.square() + qshift.square(), pmid.square() + pshift.square())
        dot = tangent_numerator(1)
        aligned = cosine(dot, (c * qmid + s * qshift).square(), (c * pmid - s * pshift).square())
        reversed_style = cosine(tangent_numerator(-1), (c * qmid - s * qshift).square(),
                                (c * pmid + s * pshift).square())
        return dict(raw=raw, pooled=cosine(raw - qspot * pspot, qspot.square(), pspot.square()),
                    shared_anchor=average(shared), plane_complement=average(complement),
                    transported_dot=average(dot), reverse_transport=average(reversed_style),
                    transport=average(aligned))


def explicit_transport(x, text, midpoint):
    """Parallel transport a projected vector along the unit sphere's short arc."""
    tangent = x - (x * text).sum(-1, keepdim=True) * text
    adjustment = (tangent * midpoint).sum(-1, keepdim=True) / (1 + (text * midpoint).sum(-1, keepdim=True))
    return tangent - adjustment * (text + midpoint)


def verify(tangent, sketch, photos, weights):
    left = sketch[:, None, :]
    right = photos[:, :, None, :]
    q = explicit_transport(left, tangent.source, tangent.center)
    p = explicit_transport(right, tangent.target, tangent.center)
    score = (normalize(q, dim=-1)[:, None] * normalize(p, dim=-1)).sum(-1)
    reverse_q = explicit_transport(left, tangent.target, tangent.center)
    reverse_p = explicit_transport(right, tangent.source, tangent.center)
    reverse_score = (normalize(reverse_q, dim=-1)[:, None] * normalize(reverse_p, dim=-1)).sum(-1)
    expected = dict(transport=score, reverse_transport=reverse_score, transported_dot=(q[:, None] * p).sum(-1))
    actual = tangent.scores(sketch, photos, weights)
    singleton = tangent.scores(sketch[:1], photos[:1, :1], weights[:1])
    checks = {mode: float(((explicit * weights[:, None]).sum(-1) - actual[mode]).abs().max())
              for mode, explicit in expected.items()}
    checks['tangency'] = max(float((a * tangent.center).sum(-1).abs().max()) for a in (q, p))
    q_expected = (1 - (left * tangent.source).sum(-1).square()).clamp_min(0).sqrt()
    p_expected = (1 - (right * tangent.target).sum(-1).square()).clamp_min(0).sqrt()
    checks['norm_preserved'] = max(float((q.norm(dim=-1) - q_expected).abs().max()),
                                   float((p.norm(dim=-1) - p_expected).abs().max()))
    checks['singleton'] = max(float((v[0, 0] - actual[mode][0, 0]).abs()) for mode, v in singleton.items())
    assert max(checks.values()) < 1e-11, checks
    return checks
