"""Select one public source rendition per concept using gallery rank agreement."""
import copy
import torch
from alias_index import aliases
from calibration import transport_bias

TEMPLATES = ['a line drawing of a {}.', 'a rough sketch of a {}.',
             'a black and white sketch of a {}.', 'an outline drawing of a {}.',
             'a pencil drawing of a {}.', 'a sketch of the object {}.']

class SelectedTextRetrieval:
    @torch.inference_mode()
    def __init__(self, base, gallery, encoder, mode):
        self.index = copy.copy(base.index)
        config = base.metadata['configuration']
        template = config['source_prompt']
        groups = aliases(self.index.words, 3)
        texts = []
        for word, group in zip(self.index.words, groups):
            names = group[:6] if mode in ['aliases', 'both'] else [word]
            templates = list(dict.fromkeys([template]+TEMPLATES)) if mode in ['templates', 'both'] else [template]
            texts.append(list(dict.fromkeys([t.format(w) for t in templates for w in names])))
        assert mode in ['identity', 'aliases', 'templates', 'both']
        embeddings = encoder.encode([t for group in texts for t in group])
        chunks = embeddings.split([len(group) for group in texts])
        assignment = self.index.photo_evidence.argmax(1)
        selected = []
        records = []
        for concept, (bank, sentences) in enumerate(zip(chunks, texts)):
            positive = assignment == concept
            npositive = int(positive.sum())
            if 0 < npositive < len(gallery):
                scores = gallery @ bank.T
                negatives = scores[~positive].T.contiguous().sort(dim=1).values
                positives = scores[positive].T.contiguous()
                lower = torch.searchsorted(negatives,positives,right=False)
                upper = torch.searchsorted(negatives,positives,right=True)
                auc = (lower+upper).float().mean(1)/(2*(len(gallery)-npositive))
                chosen = int(auc.argmax())
            else:
                auc = torch.zeros(len(bank),device=gallery.device)
                chosen = 0
            selected.append(bank[chosen])
            records.append({'selected':sentences[chosen],'candidate_texts':sentences,
                            'gallery_auc':auc.cpu().tolist(),'positive_photos':npositive})
        self.index.source = torch.stack(selected)
        if config['correction_domain'] == 'source':
            evidence = gallery @ self.index.source.T
            if config['correction_kind'] == 'median':
                center = evidence.median(0).values
                correction = -(center-center.mean())
            else:
                correction,_ = transport_bias(evidence,config['correction_temperature'])
            self.index.query_bias = config['correction_strength']*correction
        self.metadata = {'mode':mode,'source_choices':records,'base':base.metadata}

    @torch.inference_mode()
    def score(self, query):
        return self.index.score(query)
