"""Component-removal configurations for a frozen public-text baseline."""
from dataclasses import replace

def ablations(config):
    bare=replace(config,select_public_synonym=False,description_family='identity',
                 relation_depth=0,select_after_relation=False)
    return {
        'baseline':config,
        'no_source_selection':replace(config,select_public_synonym=False),
        'no_relation':replace(config,relation_depth=0),
        'no_description':replace(config,description_family='identity'),
        'no_calibration':replace(config,retrieval=replace(config.retrieval,correction_strength=0.)),
        'single_text':replace(config,retrieval=replace(config.retrieval,hypotheses=1)),
        'bare_names':bare,
        'bare_uncalibrated':replace(bare,retrieval=replace(bare.retrieval,correction_strength=0.)),
    }
