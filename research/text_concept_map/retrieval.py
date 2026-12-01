"""Frozen text-mediated retrieval. No fitting, gradients or image augmentation."""
import torch

@torch.inference_mode()
def posterior(image_features, text_features, scale=100.0):
    return (scale * image_features @ text_features.T).softmax(-1)

@torch.inference_mode()
def retrieve(query_posterior, gallery_posterior, rule='map', inner_batch=4):
    if rule == 'marginal':
        return query_posterior @ gallery_posterior.T
    if rule != 'map':
        raise ValueError(rule)
    return torch.cat([
        (q[:, None, :] * gallery_posterior[None, :, :]).amax(-1)
        for q in query_posterior.split(inner_batch)
    ])
