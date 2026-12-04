"""Public caption retrieval tasks and exact one-label average precision."""
from collections import defaultdict
import re

import torch
from torch.nn.functional import normalize


def public_documents(captions, names, coarse_count, tokenizer):
    lookup = defaultdict(set)
    for term, name in enumerate(names):
        words = tuple(re.findall('[a-z0-9]+', name.lower()))
        if words:
            lookup[words].add(term)
            lookup[words[:-1] + (words[-1] + 's',)].add(term)
    lengths = sorted({len(phrase) for phrase in lookup})
    documents, mentions = [], defaultdict(list)
    dropped = {'coarse_mention': 0, 'no_tokens': 0, 'too_long': 0}
    for index, caption in enumerate(captions):
        words = tuple(re.findall('[a-z0-9]+', caption.lower()))
        found = set()
        for length in lengths:
            if length > len(words):
                break
            for start in range(len(words) - length + 1):
                found.update(lookup.get(words[start:start + length], ()))
        if any(term < coarse_count for term in found):
            dropped['coarse_mention'] += 1
            continue
        if not words:
            dropped['no_tokens'] += 1
            continue
        if len(tokenizer.encode(caption)) > 75:
            dropped['too_long'] += 1
            continue
        row = len(documents)
        documents.append(index)
        for term in found:
            mentions[term].append(row)
    assert len(documents) + sum(dropped.values()) == len(captions)
    terms = sorted(mentions)
    counts = torch.tensor([len(mentions[t]) for t in terms])
    positions = torch.full((len(terms), int(counts.max())), -1, dtype=torch.int32)
    for row, term in enumerate(terms):
        positions[row, :len(mentions[term])] = torch.tensor(mentions[term], dtype=torch.int32)
    return documents, torch.tensor(terms), counts, positions, dropped


def source_geometry(rows, base):
    unit = normalize(rows.double(), dim=-1)
    unit = normalize(unit - (unit @ base.domain) @ base.domain.T, dim=-1)
    unit = normalize(unit - (unit @ base.common) @ base.common.T, dim=-1)
    return normalize((unit @ base.input_basis) * base.input_scale, dim=-1)


def text_atoms(base):
    return normalize(((base.target @ base.output_basis) * base.output_scale) @ base.output_basis.T, dim=-1).float()


def inverse_ranks(queries, documents):
    scores = queries @ documents.T
    order = torch.argsort(scores, dim=-1, descending=True, stable=True)
    rank = torch.empty(order.shape, dtype=torch.int32, device=order.device)
    positions = torch.arange(1, order.shape[1] + 1, dtype=torch.int32, device=order.device)
    rank.scatter_(1, order, positions.expand_as(order))
    return rank


def average_precision(positive_ranks, counts, doc_count):
    """The trailing dimension indexes all positives, followed by unused padding."""
    positions = torch.arange(1, positive_ranks.size(-1) + 1, device=positive_ranks.device)
    real = positions <= counts[..., None]
    ranked = positive_ranks.masked_fill(~real, doc_count + 1).sort(dim=-1).values
    precision = positions.double() / ranked
    return (precision * real).sum(-1) / counts


def singleton_tasks(anchors, captions, positions, counts):
    table = torch.empty((len(anchors), len(counts)), dtype=torch.float64, device=anchors.device)
    means = torch.empty((len(counts), captions.size(-1)), dtype=captions.dtype, device=captions.device)
    buckets = counts.double().log2().floor().long()
    for bucket in buckets.unique():
        ids = (buckets == bucket).nonzero().flatten()
        width = int(counts[ids].max())
        docs = positions[ids, :width].long()
        rows = captions[docs.clamp_min(0)]
        means[ids] = (rows * (docs >= 0)[..., None]).sum(1) / counts[ids, None]
    for start in range(0, len(anchors), 12):
        rank = inverse_ranks(anchors[start:start + 12], captions)
        for bucket in buckets.unique():
            ids = (buckets == bucket).nonzero().flatten()
            docs = positions[ids, :int(counts[ids].max())].long()
            table[start:start + len(rank), ids] = average_precision(rank[:, docs.clamp_min(0)], counts[ids], len(captions))
    assert table.isfinite().all() and table.min() > 0 and table.max() <= 1.000000001
    return table, means
