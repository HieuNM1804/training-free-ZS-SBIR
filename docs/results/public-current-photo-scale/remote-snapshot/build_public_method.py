"""Public-only construction API; evaluation settings are supplied explicitly."""
from dataclasses import fields
from best_index import Configuration
from public_method import PublicTextMethod,MethodConfiguration
from public_vocabulary import prepare_vocabulary

def parse_configuration(values):
    values=dict(values)
    retrieval=dict(values.pop('retrieval'))
    allowed={f.name for f in fields(Configuration)}
    assert set(retrieval)<=allowed,'Unknown retrieval configuration'
    assert set(values)<={f.name for f in fields(MethodConfiguration)}-{'retrieval'}
    return MethodConfiguration(retrieval=Configuration(**retrieval),**values)

def build_public_method(gallery,public_words,drawing_bank,photo_bank,encoder,
                        method_configuration,vocabulary_mode='identity',partition_mode='identity'):
    configuration=parse_configuration(method_configuration)
    words,drawing,photo,vocabulary=prepare_vocabulary(
        encoder,public_words,drawing_bank,photo_bank,vocabulary_mode,partition_mode,gallery)
    method=PublicTextMethod(gallery,words,drawing,photo,encoder,configuration)
    method.metadata['vocabulary_preparation']=vocabulary
    return method
