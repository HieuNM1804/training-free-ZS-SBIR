"""Background/perspective values from PerceptionCLIP's ImageNet templates."""
from itertools import product
BACKGROUND={'others':[''],'natural':['in a natural setting','outdoors in nature','in the wild'],
            'urban':['in an urban setting','city background'],'indoor':['indoors','inside a building','enclosed space']}
PERSPECTIVE={'normal':[''],'close_up':['close-up','closeup'],'cropped':['cropped'],'obscured':['hard to see']}

def combinations():
    return [(a+'_'+b,[', '.join(v for v in (x,y) if v) for x,y in product(xs,ys)])
            for a,xs in BACKGROUND.items() for b,ys in PERSPECTIVE.items()]

def phrase(role,word,context):
    stem=('a drawing of a '+word) if role=='drawing' else ('a photo of the '+word)
    return stem+(', '+context if context else '')+'.'
