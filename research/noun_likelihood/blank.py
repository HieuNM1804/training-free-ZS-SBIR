from pathlib import Path
import sys,json
P=Path('/kaggle/working/clip-rank');O=P/'generative-noun-likelihood'
sys.path.insert(0,str(P/'generative-semantic-diagnosis'))
from caption import load,fingerprint
import torch
from PIL import Image
from scoring import candidates,image_state,score

@torch.inference_mode()
def main():
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    words=json.loads((P/'words.json').read_text());model,processor,info=load();before=fingerprint(model)
    decoder,target,valid,noun,sequences=candidates(processor.tokenizer,words)
    image=Image.new('RGB',(224,224),'white')
    inputs=processor(text=['<CAPTION>'],images=[image],return_tensors='pt',padding=True)
    inputs={k:v.cuda() for k,v in inputs.items()}
    state,mask=image_state(model,inputs)
    values,error=score(model,state,mask,decoder,target,valid,noun)
    after=fingerprint(model);assert before==after
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    torch.save(dict(log_scores=values,sequences=sequences),O/'blank-scores.pt')
    report=dict(prefix_cancellation_error=error,parameter_hash_before=before,parameter_hash_after=after,loading_info=info,gradients=False,training=False)
    (O/'blank-scores.json').write_text(json.dumps(report,indent=2));print('BLANK_DONE',report,flush=True)

if __name__=='__main__':main()
