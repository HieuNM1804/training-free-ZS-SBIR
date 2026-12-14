"""Separate scalar-field alignment from the covariance available before seeing the field."""

import torch


def coefficients(d,x):
    # x is the local feature matrix divided by its scatter's square-root
    # Frobenius norm. C = x^T x has unit Frobenius norm.
    alignment=(x@d[:,:,None]).square().sum((1,2))
    trace=x.square().sum((1,2))
    unexplained=(1-alignment.square()).clamp_min(0).sqrt()
    return alignment,trace,unexplained


def read(contrast,covariance,alpha,trace):
    """Return scores up to an image-only positive scale in each query."""
    if contrast.shape!=covariance.shape:
        raise ValueError("Expected the same candidates for both score matrices")
    expected=covariance/trace[:,None].clamp_min(1e-12)
    projected=alpha[:,None]*covariance
    return {"direct":contrast,"trace":expected,"permutation":contrast-expected,
            "projection":contrast-projected,"projected":projected}


def vectorize(x,left,right):
    # Symmetric storage, inner products identical to full Frobenius.
    cov=x.transpose(1,2)@x
    multiplier=torch.where(left==right,1.,2.**.5)
    return (cov[:,left,right]*multiplier).contiguous()


def cross(x,y):
    return (x@y.transpose(1,2)).square().sum((1,2))
