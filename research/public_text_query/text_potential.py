"""Label-assisted diagnostics applied only after freezing a retrieval index."""
import torch
from lean_projection import project,project_tree

@torch.inference_mode()
def diagnose(index,query,qlabels,glabels,cut):
    s=index.state;desc=s['descriptors'];n=len(s['source'])
    table=s['photo'][:,:,None] if desc is None else desc['photo']
    count=table.shape[2];table=table.flatten(1).T
    classes=qlabels.unique().to(query.device)
    labels=glabels.to(query.device);qclass=torch.searchsorted(classes,qlabels.to(query.device))
    aps=torch.empty((len(table),len(classes)),device=query.device)
    denominator=torch.arange(1,cut+1,device=query.device)
    for lo in range(0,len(table),32):
        ranks=table[lo:lo+32].argsort(1,descending=True)[:,:cut]
        retrieved=labels[ranks]
        for c in range(0,len(classes),8):
            hits=(retrieved[:,:,None]==classes[None,None,c:c+8]).float()
            ap=(hits.cumsum(1)/denominator[None,:,None]*hits).sum(1)/hits.sum(1).clamp_min(1)
            aps[lo:lo+len(ranks),c:c+8]=ap
    aps=aps.reshape(n,count,-1)
    available=[];orders=[]
    for lo in range(0,len(query),128):
        q=query[lo:lo+128];source=project(q,s['source'],s['bias'])
        if s['tree'] is not None:source=project_tree(q,source,s['tree'])
        if desc is None:choices=torch.zeros((len(q),n),dtype=torch.long,device=q.device)
        else:choices=project(q,desc['source']).reshape(len(q),n,count).argmax(2)
        values=aps[torch.arange(n,device=q.device)[None,:],choices,qclass[lo:lo+len(q),None]]
        order=source.argsort(1,descending=True)
        available.append(values.gather(1,order));orders.append(order)
    available=torch.cat(available);orders=torch.cat(orders)
    rows=[]
    for i,c in enumerate(classes):
        mask=qclass==i
        rows.append({'class_id':int(c),'queries':int(mask.sum()),
          'best_any_text_AP':float(aps[:,:,i].max()*100),
          'top1_single_text_AP':float(available[mask,0].mean()*100),
          'topk_single_text_potential_AP':float(available[mask,:s['hypotheses']].amax(1).mean()*100)})
    report={'diagnostic_only':True,'labels_used_after_index_frozen':True,
      'not_a_bound_on_multi_text_retrieval':True,'concepts':n,'descriptors':count,
      'topk_single_text_potential':{str(k):float(available[:,:k].amax(1).mean()*100) for k in [1,2,4,8,16,32,64] if k<=n},
      'any_available_text_potential':float(available.amax(1).mean()*100),
      'any_text_any_descriptor_potential':float(aps.flatten(0,1).amax(0)[qclass].mean()*100),'classes':rows}
    return report,{'text_class_ap':aps.cpu(),'query_candidate_ap':available.cpu(),'query_candidate_order':orders.cpu()}
