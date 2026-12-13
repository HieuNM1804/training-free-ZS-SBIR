import torch
from tf_sbir.lexical_miss_channel import evidence


def test_agreement_events_and_erasure_distribution():
    # Two regions support disjoint words, the prior only supports word zero.
    mass = torch.tensor([[.25, .75]])
    local = torch.eye(2)[None]
    prior = torch.tensor([[1., 0.]])
    fields, err = evidence(mass, local, prior)
    assert err < 1e-6
    torch.testing.assert_close(fields["accepted"], prior)
    torch.testing.assert_close(fields["support"], torch.tensor([[.25]]))
    torch.testing.assert_close(fields["retained"], torch.tensor([[.625, .375]]))
    torch.testing.assert_close(fields["global_support"], torch.tensor([[.5]]))


def test_proposal_acceptance_identity_and_no_query_mixing():
    generator = torch.Generator().manual_seed(42)
    sample = lambda *shape: torch.randn(*shape, generator=generator, dtype=torch.double).softmax(-1)
    mass, patches, prior = sample(4, 49), sample(4, 49, 601), sample(4, 601)
    results, err = evidence(mass, patches, prior)
    assert err < 1e-10
    joint = .5 * (patches + prior[:, None])
    acceptance = (patches * prior[:, None]).sqrt() / joint
    assert acceptance.min() >= 0 and acceptance.max() <= 1
    accepted = (mass[:, :, None] * joint * acceptance).sum(1)
    torch.testing.assert_close(accepted, results["support"] * results["accepted"])
    torch.testing.assert_close(results["retained"].sum(1), torch.ones_like(mass[:, 0]))
    repeated, _ = evidence(mass[[2, 2]], patches[[2, 2]], prior[[2, 2]])
    for key, x in results.items():
        torch.testing.assert_close(repeated[key], x[[2, 2]])
