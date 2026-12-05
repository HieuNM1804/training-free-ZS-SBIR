import unittest

import numpy as np
import torch
from torch.nn import functional as F

from experiments.query_cue_dependence.bundle import needs_peer_data
from experiments.query_cue_dependence.crossover import make_assignments
from tf_sbir.patch_logit_evidence import normalized_parts


class QueryCueDependenceTests(unittest.TestCase):
    def test_patch_contributions_sum_to_the_change_under_both_normalizations(self):
        generator = torch.Generator().manual_seed(42)
        original = torch.randn(4, 12, dtype=torch.float64, generator=generator)
        parts = torch.randn(4, 7, 12, dtype=torch.float64, generator=generator)
        parts[0] = 0
        updated = original + parts.sum(dim=1)

        unit_delta = normalized_parts(original, updated, parts).sum(dim=1)
        torch.testing.assert_close(unit_delta, F.normalize(updated) - F.normalize(original))

        norm_delta = normalized_parts(original, updated, parts, center=True, eps=1e-5).sum(dim=1)
        expected = F.layer_norm(updated, (12,)) - F.layer_norm(original, (12,))
        torch.testing.assert_close(norm_delta, expected)

    def test_peer_swaps_are_bijections_and_keep_the_unpaired_query(self):
        paths, labels, source_ids = [], [], []
        for label in range(3):
            for source in range(3):
                for sketch in range(2):
                    paths.append(f"Sketchy/sketch/c{label}/photo-{source}-{sketch}.png")
                    labels.append(label)
                    source_ids.append((label, source))
        paths.append("Sketchy/sketch/c0/singleton-1.png")
        labels = np.asarray([*labels, 0])
        source_ids.append((0, 3))

        indices = np.arange(len(paths))
        for repeat in range(4):
            permutations, _ = make_assignments(paths, labels, repeat)
            for name, perm in permutations.items():
                np.testing.assert_array_equal(np.sort(perm), indices)
                self.assertEqual(perm[-1], indices[-1])
                self.assertTrue((perm[:-1] != indices[:-1]).all())
                for query, peer in enumerate(perm[:-1]):
                    self.assertEqual(labels[query] == labels[peer], name != "other_class")
                    self.assertEqual(source_ids[query] == source_ids[peer], name == "instance")

    def test_release_flags_peer_dependent_scores_separately_from_single_sketch_controls(self):
        self.assertTrue(needs_peer_data("crossover", "instance_0/word_only"))
        self.assertTrue(needs_peer_data("error-localization", "query_class_loo"))
        self.assertFalse(needs_peer_data("crossover", "word_times_visual"))
        self.assertFalse(needs_peer_data("error-localization", "actual"))
