# Novelty boundary for intervention fingerprints

The response fingerprint diagnostic does not establish a new retrieval principle. Introduce a fixed vector of multiplicative MLP gates a and write the normalized frozen-network embedding as f(x,a). With fixed intervention directions d_j, its measured response is r_j(x)=f(x,a)-f(x,a-epsilon*d_j). Under differentiability, r_j(x)/epsilon approaches J_a(x)d_j as epsilon approaches zero. Concatenating these responses and taking a dot product therefore approaches a directional tangent kernel:

K(x,y) = sum_j d_j^T J_a(x)^T J_a(y) d_j.

This is a mathematical observation about the proposed diagnostic, not a claim that finite neuron deletion is identical to the standard parameter NTK. Full deletion can have large nonlinear effects; per-image normalization and activation-dependent directions require additional care. The relation nevertheless removes any defensible claim that response-vector similarity alone is an independent new principle. A cross-domain contribution would need additional identifiable structure and evidence that it solves a sketch-specific failure.

Relevant primary sources: [Neural Tangent Kernel, NeurIPS 2018](https://proceedings.neurips.cc/paper/2018/hash/5a4be1fa34e62bb8a6ec6b91d2462f5a-Abstract.html); [Fisher kernels, NeurIPS 1998](https://proceedings.neurips.cc/paper/1998/hash/db1915052d15f7815c8b88e879465a1e-Abstract.html). The Fisher kernel is related precedent for model-sensitivity representations, not an identity for this experiment: this diagnostic has neither a generative likelihood score nor a Fisher-information metric.

The measured top-200 gains are retained as controls. They do not justify choosing the fingerprint as the paper method. Broad claims about all causal interventions or all frozen CLIP methods would not follow from these negative results.
