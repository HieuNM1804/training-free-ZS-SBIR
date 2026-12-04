"""Compare two patch pairings that have identical endpoints and distances."""
import torch


def horizontal_edges(ink):
    """Maximum eight-neighbour continuity across each internal column border."""
    border = torch.arange(32, 224, 32, device=ink.device)
    before = ink[..., border - 1].reshape(len(ink), 7, 32, 6)
    after = ink[..., border].reshape_as(before)
    zero = torch.zeros_like(after[:, :, :1])
    above = torch.cat((zero, after[:, :, :-1]), dim=2)
    below = torch.cat((after[:, :, 1:], zero), dim=2)
    return torch.minimum(before, torch.maximum(after, torch.maximum(above, below))).amax(2)


def patch_pairings(value):
    """Return the two equally spaced pairings per square of four patch values."""
    upper_left = value[:, :-1, :-1]
    upper_right = value[:, :-1, 1:]
    lower_left = value[:, 1:, :-1]
    lower_right = value[:, 1:, 1:]
    horizontal = upper_left * upper_right + lower_left * lower_right
    vertical = upper_left * lower_left + upper_right * lower_right
    return horizontal, vertical


def orientations(ink):
    assert ink.ndim == 3 and ink.shape[1:] == (224, 224)
    mass = ink.reshape(len(ink), 7, 32, 7, 32).mean((2, 4))
    filled = mass > 0
    occupied = (filled[:, :-1, :-1] & filled[:, :-1, 1:] &
                filled[:, 1:, :-1] & filled[:, 1:, 1:])
    h = horizontal_edges(ink)
    v = horizontal_edges(ink.transpose(1, 2)).transpose(1, 2)
    connection = (h[:, :-1] + h[:, 1:] - v[:, :, :-1] - v[:, :, 1:]) * occupied
    dense_h, dense_v = patch_pairings(mass)
    return connection, (dense_h - dense_v).sign()


def likelihoods(profile, connection, density):
    horizontal, vertical = patch_pairings(profile)
    total = horizontal + vertical
    weight = connection.abs()
    denominator = (weight[..., None] * total).sum((1, 2))
    eligible = weight.sum((1, 2)) > 0
    denominator = torch.where(eligible[:, None], denominator, 1.)
    curves = {}
    for name, direction in (('continuity', connection.sign()), ('density', density),
                            ('reversed', -connection.sign())):
        preferred = torch.where(direction[..., None] > 0, horizontal,
                                torch.where(direction[..., None] < 0, vertical, total / 2))
        chosen = (weight[..., None] * preferred).sum((1, 2))
        curves[name] = torch.where(eligible[:, None], chosen / denominator, 0.5)
    assert all(x.isfinite().all() and (x > 0).all() and (x <= 1).all() for x in curves.values())
    return curves


def verify(device):
    ink = torch.zeros((2, 224, 224), device=device, dtype=torch.double)
    ink[0, 10, 8:56] = 1
    ink[0, 46, 8:56] = 1
    ink[1] = ink[0].T
    connection, density = orientations(ink)
    assert connection[0, 0, 0] == 2 and connection[1, 0, 0] == -2
    assert (connection != 0).sum().item() == 2
    profile = torch.full((2, 7, 7, 2), 0.5, device=device, dtype=torch.double)
    profile[0, 0, :2, 0] = 0.9
    profile[0, 1, :2, 0] = 0.1
    profile[0, :, :, 1] = 1 - profile[0, :, :, 0]
    profile[1] = profile[0].transpose(0, 1)
    result = likelihoods(profile, connection, density)
    assert torch.allclose(result['continuity'], profile.new_full((2, 2), .82), rtol=0, atol=1e-15)
    flat = likelihoods(torch.full_like(profile, .5), connection, density)
    assert all(torch.equal(x, torch.full_like(x, .5)) for x in flat.values())
    blank, _ = orientations(torch.zeros_like(ink))
    assert torch.equal(likelihoods(profile, blank, density)['continuity'], profile.new_full((2, 2), .5))
