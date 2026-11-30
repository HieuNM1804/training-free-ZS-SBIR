from pathlib import Path
import sys,os,hashlib,zipfile
P=Path('/kaggle/working/clip-rank/generative-semantic-diagnosis');M=P/'model';V=P/'vendor'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',USE_TF='0',USE_FLAX='0')
sys.path.insert(0,str(V));sys.path.insert(0,str(P))
import torch
from transformers import CLIPImageProcessor,BartTokenizerFast
from model.configuration_florence2 import Florence2Config
from model.modeling_florence2 import Florence2ForConditionalGeneration
from model.processing_florence2 import Florence2Processor
from PIL import Image

def fingerprint(model):
    h=hashlib.sha256()
    for name,p in model.state_dict().items():
        h.update(name.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def load():
    import transformers,tokenizers
    assert transformers.__version__=='4.51.3' and tokenizers.__version__=='0.21.4'
    assert hashlib.sha256((M/'model.safetensors').read_bytes()).hexdigest()=='03075d2d2d2bbd3e180b9ba0afae4aa8563226e2d32911656966e05b2f2ee060'
    model,info=Florence2ForConditionalGeneration.from_pretrained(str(M),local_files_only=True,torch_dtype=torch.float32,attn_implementation='eager',output_loading_info=True)
    assert not info['missing_keys'] and not info['unexpected_keys'] and not info['error_msgs'],info
    model=model.cuda().eval().requires_grad_(False)
    processor=Florence2Processor(CLIPImageProcessor.from_pretrained(str(M),local_files_only=True),BartTokenizerFast.from_pretrained(str(M),local_files_only=True))
    return model,processor,info

@torch.inference_mode()
def generate(model,processor,paths,batch_size=4):
    captions=[];tokens=[]
    for start in range(0,len(paths),batch_size):
        images=[]
        for path in paths[start:start+batch_size]:
            if path is None:images.append(Image.new('RGB',(224,224),'white'))
            else:
                with Image.open(path) as image:images.append(image.convert('RGB'))
        inputs=processor(text=['<CAPTION>']*len(images),images=images,return_tensors='pt',padding=True)
        inputs={k:v.cuda() for k,v in inputs.items()}
        out=model.generate(**inputs,max_new_tokens=48,do_sample=False,num_beams=1,use_cache=False)
        strings=processor.batch_decode(out,skip_special_tokens=True)
        captions.extend(strings);tokens.extend(out.cpu().tolist())
        for image in images:image.close()
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    return captions,tokens
