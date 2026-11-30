import torch
from transformers.modeling_outputs import BaseModelOutput

def candidates(tokenizer,words):
    prefix=tokenizer.encode('a black and white drawing of a',add_special_tokens=False)
    sequences=[]
    for word in words:
        body=tokenizer.encode('a black and white drawing of a '+word,add_special_tokens=False)
        assert body[:len(prefix)]==prefix
        sequences.append([0]+body+[2])
    length=max(map(len,sequences));target=torch.ones((len(words),length),dtype=torch.long)
    valid=torch.zeros_like(target,dtype=torch.bool)
    for i,sequence in enumerate(sequences):
        target[i,:len(sequence)]=torch.tensor(sequence);valid[i,:len(sequence)]=True
    noun=valid&(torch.arange(length)[None]>=len(prefix)+1)
    decoder=torch.ones_like(target);decoder[:,0]=2;decoder[:,1:]=target[:,:-1]
    return decoder.cuda(),target.cuda(),valid.cuda(),noun.cuda(),sequences

@torch.inference_mode()
def image_state(model,inputs):
    visual=model._encode_image(inputs['pixel_values'])
    task=model.get_input_embeddings()(inputs['input_ids'])
    embedding,mask=model._merge_input_ids_with_image_features(visual,task)
    hidden=model.language_model.get_encoder()(inputs_embeds=embedding,attention_mask=mask,return_dict=True).last_hidden_state
    return hidden,mask

@torch.inference_mode()
def logits(model,state,mask,decoder):
    count=len(decoder)
    encoder=BaseModelOutput(last_hidden_state=state.expand(count,-1,-1).contiguous())
    out=model.language_model(encoder_outputs=encoder,attention_mask=mask.expand(count,-1),decoder_input_ids=decoder,decoder_attention_mask=decoder!=1,use_cache=False,return_dict=True)
    return out.logits.float()

@torch.inference_mode()
def score(model,state,mask,decoder,target,valid,noun,batch=32):
    result=[];complete=[]
    for start in range(0,len(decoder),batch):
        stop=start+batch;z=logits(model,state,mask,decoder[start:stop])
        logp=z.log_softmax(-1).gather(-1,target[start:stop,:,None]).squeeze(-1)
        result.append((logp*noun[start:stop]).sum(1));complete.append((logp*valid[start:stop]).sum(1))
    result=torch.cat(result);complete=torch.cat(complete)
    error=float((result.softmax(0)-complete.softmax(0)).abs().max())
    assert error<2e-5,error
    assert torch.isfinite(result).all()
    return result.cpu(),error
