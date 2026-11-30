import torch

@torch.inference_mode()
def subsets(raw,bank):
    outputs={k:[] for k in ['entropy','largest','random']};indices={k:[] for k in outputs}
    areas=raw['crops'][:,:,2].float()*raw['crops'][:,:,3].float()
    fractions=areas/areas[:,:1]
    for i,f in enumerate(raw['features']):
        p=((f.cuda()@bank.T)/.01).softmax(1)
        choices=dict(entropy=raw['diagnostics'][i]['order'][:19],largest=areas[i].argsort(descending=True,stable=True)[:19],random=torch.randperm(64,generator=torch.Generator().manual_seed(137+i))[:19])
        for name,ix in choices.items():
            assert len(ix.unique())==19 and ix.min()>=0 and ix.max()<64
            outputs[name].append(p[ix.cuda()].mean(0));indices[name].append(ix)
        assert torch.equal(outputs['entropy'][-1].cpu(),raw['outputs']['selected_mean'][i])
        assert areas[i,choices['largest']].min()>=areas[i].sort(descending=True).values[18]
    outputs={k:torch.stack(v) for k,v in outputs.items()};indices={k:torch.stack(v) for k,v in indices.items()}
    profile={}
    for name,ix in indices.items():
        overlap=(ix[:,:,None]==indices['entropy'][:,None,:]).any(-1).float().mean()
        profile[name]=dict(mean_area=float(fractions.gather(1,ix).mean()),mean_entropy_overlap=float(overlap))
    return outputs,indices,profile
