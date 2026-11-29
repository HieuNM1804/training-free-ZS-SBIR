"""Public-word causal head screen, with exact suffix replay."""
from common import *
from intervention import HeadAblation
import time

@torch.inference_mode()
def main(part):
    start=time.time();m=model();before=digest(m);op=HeadAblation(m)
    real,perm,meta=word_images();ids=torch.randperm(601,generator=torch.Generator().manual_seed(42))[:64]
    x=torch.cat((real[ids],perm[ids]));labels=ids.repeat(2).cuda()
    bank=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    blocks=m.visual.transformer.resblocks;layers=list(range(part*6,(part+1)*6))
    cached={j:[] for j in layers};handles=[]
    for j in layers:
        def capture(module,args,j=j):cached[j].append(args[0].detach().cpu())
        handles.append(blocks[j].register_forward_pre_hook(capture))
    base=torch.cat([normalize(m.encode_image(a.cuda()),dim=-1).cpu() for a in x.split(32)])
    for h in handles:h.remove()
    cached={j:torch.cat(v,dim=1) for j,v in cached.items()};bm=margin(base.cuda(),bank,labels)
    changes={};replay_error=0.;direct_error=0.
    for j in layers:
        for head in range(12):
            op.set([(j,head)]);z=[]
            for a in cached[j].split(32,dim=1):
                a=a.cuda()
                for block in blocks[j:]:a=block(a)
                z.append(normalize(m.visual.ln_post(a[0])@m.visual.proj,dim=-1))
            z=torch.cat(z);drop=bm-margin(z,bank,labels)
            changes[str(j)+'_'+str(head)]=drop.cpu()
            if head==0:
                full=normalize(m.encode_image(x[:3].cuda()),dim=-1)
                replay_error=max(replay_error,(full-z[:3]).abs().max().item())
                assert replay_error<1e-5,replay_error
        print('layer',j,'seconds',round(time.time()-start,2),flush=True)
    op.set();native=normalize(m.encode_image(x[:3].cuda()),dim=-1)
    empty_error=(native-base[:3].cuda()).abs().max().item();assert empty_error<1e-5
    direct_error=op.max_error;op.close();check_frozen(m,before)
    torch.save(dict(changes=changes,indices=ids,base_margin=bm.cpu()),O/('calibration-'+str(part)+'.pt'))
    report=dict(part=part,layers=layers,indices=ids.tolist(),seconds=time.time()-start,parameter_sha256=before,suffix_replay_error=replay_error,empty_intervention_error=empty_error,direct_attention_error=direct_error)
    (O/('calibration-'+str(part)+'.json')).write_text(json.dumps(report,indent=2))
    if part==0:(O/'rendering.json').write_text(json.dumps(meta))

if __name__=='__main__':main(int(sys.argv[1]))
