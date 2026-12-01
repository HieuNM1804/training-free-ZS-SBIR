"""Export constructed public retrieval as plain tensors and scalar constants."""
import torch

def cpu(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().contiguous()
    if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu(v) for v in value)
    return value

@torch.inference_mode()
def export_index(method):
    core=method.retrieval;tree=None
    if hasattr(core,'state') and core.state.get('format_version')==1:
        return cpu(core.state)
    while not hasattr(core,'index'):
        if hasattr(core,'node_count'):
            assert tree is None
            tree={'node_count':core.node_count,'leaf_nodes':core.leaf_nodes,
                  'leaf_ids':core.leaf_ids,'internal':core.internal,
                  'source':core.source,'bias':core.bias if core.internal else None,
                  'groups':core.group_batches,'paths':core.path_batches}
        core=core.retrieval if hasattr(core,'retrieval') else core.core
    index=core.index;descriptors=None
    if hasattr(core,'table') and core.mode!='identity':
        allowed={'shape':list(range(8)),'parts':[0]+list(range(8,20)),
                 'view':[0]+list(range(20,24)),'all':list(range(24))}[core.mode]
        descriptors={'source':core.source[:,allowed].flatten(0,1),
                     'photo':core.table[:,:,allowed], 'count':len(allowed)}
    artifact={'format_version':1,'source':index.source,'bias':index.query_bias,
              'photo':index.photo_evidence,'hypotheses':index.hypotheses,
              'query_prior':index.query_prior,'tree':tree,'descriptors':descriptors}
    assert index.source.shape[1]==512
    assert not index.source.requires_grad and not index.photo_evidence.requires_grad
    return cpu(artifact)
