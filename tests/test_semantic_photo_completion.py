import unittest

import torch
from torch.nn import functional as F

from tf_sbir.semantic_photo_completion import PhotoCoordinates, helmert, matched_angle


class PhotoCompletionTests(unittest.TestCase):
    def test_named_contrasts_ignore_a_common_addition_to_every_logit(self):
        h = helmert(8, torch.device("cpu"))
        torch.testing.assert_close(h @ h.T, torch.eye(7, dtype=h.dtype))
        torch.testing.assert_close(h.sum(1), torch.zeros(7, dtype=h.dtype))

    def test_rotation_changes_only_the_selected_subspace_and_preserves_its_length(self):
        generator = torch.Generator().manual_seed(42)
        x = F.normalize(torch.randn(3, 10, generator=generator), dim=1)
        target = F.normalize(torch.randn(3, 10, generator=generator), dim=1)
        basis = torch.eye(10, dtype=torch.float64)[:3].expand(3, -1, -1)
        reliability = torch.eye(3, dtype=torch.float64).expand(3, -1, -1)
        operator = PhotoCoordinates.__new__(PhotoCoordinates)
        v = operator.repair(x, target, basis, reliability)
        torch.testing.assert_close(v["rotate"][:, 3:], x[:, 3:])
        torch.testing.assert_close(v["rotate"][:, :3].norm(dim=1), x[:, :3].norm(dim=1))
        torch.testing.assert_close(F.normalize(v["rotate"][:, :3]), F.normalize(target[:, :3]))
        torch.testing.assert_close(v["replace"], v["reliable"])
        expected = F.normalize(torch.cat((target[:, :3], x[:, 3:]), dim=1))
        torch.testing.assert_close(v["replace"], expected)

    def test_wrong_direction_control_has_the_same_angle_to_the_sketch(self):
        generator = torch.Generator().manual_seed(42)
        x, y, ref = (F.normalize(torch.randn(4, 10, generator=generator)) for _ in range(3))
        wrong = matched_angle(x, y, ref)
        torch.testing.assert_close((x * y).sum(1), (x * wrong).sum(1))
        torch.testing.assert_close(wrong.norm(dim=1), torch.ones(4))
