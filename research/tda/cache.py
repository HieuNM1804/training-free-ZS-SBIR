"""TDA cache selection and kernel sums; immutable encoder features."""
import math
import numpy as np
import torch

class Cache:
    def __init__(self,words,width,device):
        self.words=words
        self.pk=torch.zeros(words,3,width,device=device)
        self.nk=torch.zeros(words,2,width,device=device)
        self.pv=torch.zeros(words,3,device=device)
        self.nv=torch.zeros(words,2,words,device=device)
        self.pn=np.zeros(words,dtype=int);self.nn=np.zeros(words,dtype=int)
        self.pl=np.full((words,3),np.inf);self.nl=np.full((words,2),np.inf)
        self.neg_eligible=0

    def insert(self,pred,feature,loss,probability):
        def location(count,losses,capacity):
            if count[pred]<capacity:
                slot=int(count[pred]);count[pred]+=1
            else:
                slot=int(np.argmax(losses[pred]))
                if loss>=losses[pred,slot]:return None
            losses[pred,slot]=loss
            return slot
        slot=location(self.pn,self.pl,3)
        if slot is not None:
            self.pk[pred,slot]=feature;self.pv[pred,slot]=1
        if .2<loss/math.log2(self.words)<.5:
            self.neg_eligible+=1;slot=location(self.nn,self.nl,2)
            if slot is not None:
                self.nk[pred,slot]=feature
                self.nv[pred,slot]=((probability>.03)&(probability<1)).float()

    def corrections(self,feature):
        pa=(self.pk.flatten(0,1)@feature).reshape(self.words,3)
        positive=2*(torch.exp(-5+5*pa)*self.pv).sum(1)
        na=self.nk.flatten(0,1)@feature
        negative=.117*(torch.exp(-1+na)@self.nv.flatten(0,1))
        return positive,negative

    def summary(self):
        return dict(positive_items=int(self.pn.sum()),negative_items=int(self.nn.sum()),
            positive_words=int((self.pn>0).sum()),negative_words=int((self.nn>0).sum()),
            negative_eligible=self.neg_eligible)
