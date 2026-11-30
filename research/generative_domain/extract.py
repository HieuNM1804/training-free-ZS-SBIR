from pathlib import Path
import sys,json,time
P=Path('/kaggle/working/clip-rank');O=P/'generative-domain-factorial'
sys.path.insert(0,str(P/'generative-semantic-diagnosis'))
from caption import load,fingerprint
import torch
from PIL import Image
from scoring import candidates,image_state,logits,score

@torch.inference_mode()
def main(split,shard):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();sys.path.insert(0,str(P/'contour-occupancy'))
    import data
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,_,_=data.load('photo',classes)
    selected=torch.randperm(len(paths),generator=torch.Generator().manual_seed(137))[:256]
    selected=selected[shard*128:(shard+1)*128]
    record=dict(paths=[paths[i] for i in selected.tolist()])
    words=json.loads((P/'words.json').read_text());model,processor,info=load();before=fingerprint(model)
    decoder,target,valid,noun,sequences=candidates(processor.tokenizer,words)
    values=[];errors=[];fixture={}
    for index,path in enumerate(record['paths']):
        with Image.open(path) as source:image=source.convert('RGB')
        inputs=processor(text=['<CAPTION>'],images=[image],return_tensors='pt',padding=True)
        inputs={k:v.cuda() for k,v in inputs.items()};image.close()
        state,mask=image_state(model,inputs)
        if index==0:
            full=model(input_ids=inputs['input_ids'].expand(2,-1),pixel_values=inputs['pixel_values'].expand(2,-1,-1,-1),decoder_input_ids=decoder[:2],decoder_attention_mask=decoder[:2]!=1,use_cache=False,return_dict=True).logits
            cached=logits(model,state,mask,decoder[:2]);error=float((full-cached).abs().max());assert error<2e-4,error
            a,_=score(model,state,mask,decoder[:2],target[:2],valid[:2],noun[:2],batch=1)
            b,_=score(model,state,mask,decoder[:2],target[:2],valid[:2],noun[:2],batch=2)
            sequential=float((a-b).abs().max());assert sequential<2e-4,sequential
            fixture=dict(cached_logit_error=error,sequential_score_error=sequential)
        value,error=score(model,state,mask,decoder,target,valid,noun)
        values.append(value);errors.append(error)
        if (index+1)%16==0:print('SCORED',split,index+1,time.time()-start,flush=True)
    after=fingerprint(model);assert before==after
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    torch.save(dict(log_scores=torch.stack(values),sequences=sequences),O/(split+'-'+str(shard)+'-scores.pt'))
    out=dict(split=split,paths=record['paths'],selected=selected.tolist(),shard=shard,fixture=fixture,prefix_cancellation_max_error=max(errors),parameter_hash_before=before,parameter_hash_after=after,loading_info=info,seconds=time.time()-start,gradients=False,training=False)
    (O/(split+'-'+str(shard)+'-scores.json')).write_text(json.dumps(out,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for split in sys.argv[2:]:main(split,int(sys.argv[1]))
