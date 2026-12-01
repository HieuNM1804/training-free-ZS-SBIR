"""Public-only text-mediated retrieval with an explicit, frozen configuration."""
from dataclasses import dataclass,field,asdict
import torch
from best_index import Configuration,PublicRetrieval
from selected_text import SelectedTextRetrieval
from description_index import PublicDescriptionRetrieval
from relation_index import RelationalPhotoRetrieval,relation_phrase

@dataclass(frozen=True)
class MethodConfiguration:
    retrieval:Configuration=field(default_factory=Configuration)
    select_public_synonym:bool=False
    description_family:str='identity'
    relation_depth:int=0
    relation_style:str='kind'
    select_after_relation:bool=False
    source_sentence_style:str='identity'
    source_sentence_count:int=1
    tree_depth:int=0
    coarsening_tolerance:float|None=None
    coarsening_metric:str='auc'
    coarsening_folds:int=1
    coarsening_partition:str='legacy'
    source_rendering_prompt:str|None=None

class PublicTextMethod:
    @torch.inference_mode()
    def __init__(self,gallery,public_words,drawing_bank,photo_bank,encoder,configuration):
        assert len(public_words)==len(drawing_bank)==len(photo_bank)
        assert gallery.ndim==drawing_bank.ndim==photo_bank.ndim==2
        assert gallery.shape[1]==drawing_bank.shape[1]==photo_bank.shape[1]
        base=PublicRetrieval(gallery,public_words,drawing_bank,photo_bank,encoder,configuration.retrieval)
        if configuration.select_after_relation:
            from cycle_selection import CycleSelectedRetrieval
            self.retrieval=CycleSelectedRetrieval(base,gallery,encoder,configuration.retrieval,configuration.relation_depth,configuration.relation_style,configuration.description_family,'aliases' if configuration.select_public_synonym else 'identity')
            self.metadata={'configuration':asdict(configuration),'retrieval':self.retrieval.metadata,'public_word_count':len(public_words),'uses_query_batch_statistics':False}
            self._apply_source_sentence(gallery,encoder,configuration)
            self._apply_tree(gallery,encoder,configuration)
            self._apply_coarsening(gallery,encoder,configuration)
            self._apply_rendering(gallery,encoder,configuration)
            return
        self.retrieval=SelectedTextRetrieval(base,gallery,encoder,'aliases') if configuration.select_public_synonym else base
        names=base.index.words
        if configuration.select_public_synonym:
            prefix,suffix=configuration.retrieval.source_prompt.split('{}')
            names=[r['selected'][len(prefix):-len(suffix)] for r in self.retrieval.metadata['source_choices']]
        if configuration.relation_depth:
            self.retrieval=RelationalPhotoRetrieval(self.retrieval,gallery,encoder,configuration.retrieval,configuration.relation_depth,configuration.relation_style)
        if configuration.description_family!='identity':
            target_names=[relation_phrase(w,configuration.relation_depth,configuration.relation_style) for w in base.index.words]
            described=PublicDescriptionRetrieval(self.retrieval,gallery,encoder,configuration.retrieval,names,target_names)
            described.mode=configuration.description_family
            self.retrieval=described
        self.metadata={'configuration':asdict(configuration),'retrieval':self.retrieval.metadata,
                       'public_word_count':len(public_words),'uses_query_batch_statistics':False}
        self._apply_source_sentence(gallery,encoder,configuration)
        self._apply_tree(gallery,encoder,configuration)
        self._apply_coarsening(gallery,encoder,configuration)
        self._apply_rendering(gallery,encoder,configuration)

    @torch.inference_mode()
    def _apply_rendering(self,gallery,encoder,configuration):
        if configuration.source_rendering_prompt is None:return
        assert configuration.coarsening_tolerance is not None
        from rendering_sentence import build_rendering_sentence
        self.retrieval,rendering=build_rendering_sentence(self,gallery,encoder,configuration,configuration.source_rendering_prompt)
        self.metadata['source_rendering']=rendering

    @torch.inference_mode()
    def _apply_coarsening(self,gallery,encoder,configuration):
        if configuration.coarsening_tolerance is None:return
        from coarsening_index import CoarseningStudy
        previous=self.metadata
        if configuration.coarsening_folds>1:
            assert configuration.coarsening_metric=='average_precision'
            from stable_coarsening import StableCoarseningStudy
            study=StableCoarseningStudy(self,gallery,encoder,configuration,folds=configuration.coarsening_folds,partition_mode=configuration.coarsening_partition)
        else:
            study=CoarseningStudy(self,gallery,encoder,configuration,selection_metric=configuration.coarsening_metric)
        self.retrieval,decisions=study.build(configuration.coarsening_tolerance)
        self.metadata={'configuration':asdict(configuration),'coarsening':decisions,
            'base':previous,'public_word_count':previous['public_word_count'],
            'uses_query_batch_statistics':False}

    @torch.inference_mode()
    def _apply_tree(self,gallery,encoder,configuration):
        if not configuration.tree_depth:return
        from tree_decoder import TreeTextRetrieval
        public_count=self.metadata['public_word_count']
        wrapped=TreeTextRetrieval(self,gallery,encoder,configuration,configuration.tree_depth)
        self.retrieval=wrapped
        self.metadata={'configuration':asdict(configuration),'retrieval':wrapped.metadata,
                       'public_word_count':public_count,'uses_query_batch_statistics':False}

    @torch.inference_mode()
    def _apply_source_sentence(self,gallery,encoder,configuration):
        if configuration.source_sentence_style=='identity':return
        from lexical_sentence import LexicalSentenceRetrieval
        public_count=self.metadata['public_word_count']
        wrapped=LexicalSentenceRetrieval(self,gallery,encoder,configuration,configuration.source_sentence_style,configuration.source_sentence_count)
        self.retrieval=wrapped
        self.metadata={'configuration':asdict(configuration),'retrieval':wrapped.metadata,
                       'public_word_count':public_count,'uses_query_batch_statistics':False}

    @torch.inference_mode()
    def score(self,query):
        return self.retrieval.score(query)
