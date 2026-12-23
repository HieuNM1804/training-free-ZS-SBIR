"""Frozen public-text retrieval index. No benchmark metadata enters this module."""
import torch
from inference import PublicTextIndex
from coverage_scale import coverage_order
from calibration import transport_bias
from hypotheses import maximum_text_evidence

class FrozenPublicTextRetrieval:
    @torch.inference_mode()
    def __init__(self, gallery, public_words, drawing_bank, photo_bank, query_bank,
                 size=32, coverage_scale=70., pool=2048, bias_strength=.5,
                 hypotheses=4, query_prior=1., photo_bias=0.):
        index = PublicTextIndex(gallery, drawing_bank, photo_bank)
        order, coverage = coverage_order(index, budget=size, pool=pool,
                                        temperature_scale=coverage_scale)
        self.indices = order
        self.words = [public_words[i] for i in order.cpu().tolist()]
        self.source = query_bank[order]
        photo_scores = index.gallery_logits[:, order]
        bias, diagnostic = transport_bias(photo_scores, .05)
        self.query_bias = bias_strength * bias
        adjusted = 100 * (photo_scores + photo_bias * bias)
        self.photo_evidence = adjusted - torch.logsumexp(adjusted, 1, keepdim=True)
        self.hypotheses = hypotheses
        self.query_prior = query_prior
        self.metadata = {'size':size,'coverage_scale':coverage_scale,'pool':pool,
                         'bias_strength':bias_strength,'hypotheses':hypotheses,
                         'query_prior':query_prior,'photo_bias':photo_bias,
                         'coverage':coverage,'gallery_balance':diagnostic,
                         'target_names_used':False,'query_independent':True}

    @torch.inference_mode()
    def score(self, query_features):
        query_scores = self.project(query_features)
        return maximum_text_evidence(query_scores, self.photo_evidence,
                                     self.hypotheses, self.query_prior)

    @torch.inference_mode()
    def project(self, query_features):
        # Fixed GEMM shape and float64 accumulation remove batch-shape roundoff.
        result = []
        for part in query_features.split(128):
            block = torch.zeros((128, part.shape[1]), dtype=torch.float64,
                                device=part.device)
            block[:len(part)] = part.double()
            projected = (block @ self.source.double().T)[:len(part)].float()
            result.append(projected + self.query_bias)
        return torch.cat(result)