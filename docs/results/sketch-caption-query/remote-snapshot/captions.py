import sys,json,torch
from common import P,load_model,digest,HASH,TextCache,canon
O=P/'sketch-caption-query';O.mkdir(exist_ok=True)
ATTRIBUTES=['',' with a round shape',' with a long narrow shape',' with a curved shape',' with a rectangular shape',' with a triangular shape',' with a symmetrical shape',' with a pointed end',' with a handle',' with wheels',' with wings',' with a tail',' with long legs',' with short legs',' with a long neck',' with a large head',' with branches',' with leaves',' with a flat surface',' with several openings',' viewed from the side',' viewed from the front',' seen from above',' standing upright']
@torch.inference_mode()
def encode(role):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 words=json.loads((P/'words.json').read_text());classes=json.loads((P/'sketchy/classes.json').read_text())
 words=list(dict.fromkeys(words+[canon(c) for cs in classes.values() for c in cs]))
 prefix='a drawing of a ' if role=='drawing' else 'a photo of the '
 sentences=[prefix+w+attr+'.' for w in words for attr in ATTRIBUTES]
 model,tok=load_model();cache=TextCache(model,tok);bank=cache.encode(sentences).reshape(len(words),len(ATTRIBUTES),-1)
 assert digest(model)==HASH
 torch.save({'words':words,'attributes':ATTRIBUTES,'bank':bank},O/(role+'.pt'))
 (O/(role+'.json')).write_text(json.dumps({'role':role,'words':len(words),'attributes':ATTRIBUTES,'text_queries':len(sentences),'parameter_hash':HASH,'training':False,'gradients':False},indent=2))
 print('ENCODED',role,len(sentences),flush=True)
if __name__=='__main__':encode(sys.argv[1])
