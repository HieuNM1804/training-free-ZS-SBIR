"""Geometric consensus of frozen text-context posteriors; no image augmentation."""
import torch

@torch.inference_mode()
def semantic_consensus(features, text_banks, scale):
    # Geometric mean of per-context softmax distributions, normalized over concepts.
    # Context partition functions cancel during this final normalization.
    logits = torch.stack([features @ bank.T for bank in text_banks]).mean(0)
    return (scale * logits).softmax(-1)

@torch.inference_mode()
def retrieve(query, gallery):
    return query @ gallery.T
