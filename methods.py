import torch
from torch import nn
import torch.nn.functional as F
from model import constraints, encode

class Correction(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode=mode
        # CNN receives 9 channels; use a wider hidden layer to match the FM capacity.
        width=26 if mode=="CNN" else 24
        self.net=nn.Sequential(nn.Conv2d(9 if mode=="CNN" else 14,width,3,padding=1),
            nn.SiLU(),nn.Conv2d(width,width,3,padding=1),nn.SiLU(),nn.Conv2d(width,4,1))

    def condition(self,x,p,c):
        if self.mode=="NoTime":
            c=torch.zeros_like(c)
        return torch.cat([x,p,c[:,None,None,None].expand_as(x[:,:1])],1)

    def loss(self,x,p,y,c):
        cond=self.condition(x,p,c)
        if self.mode=="CNN":
            return F.mse_loss(self.net(cond),y-p)
        t=torch.rand(len(x),1,1,1)
        eps=torch.randn_like(x)*.15
        z=eps.lerp(y-p,t)
        v=self.net(torch.cat([cond,z,t.expand_as(x[:,:1])],1))
        obj=F.mse_loss(v,y-p-eps)
        if self.mode!="FM":
            m,n=constraints(x,p+z+(1-t)*v)
            if self.mode!="Pos":
                obj=obj+2*m.square().mean()
            if self.mode!="Mass":
                obj=obj+2*n.mean()
        return obj

    def delta(self,x,p,c,eps):
        cond=self.condition(x,p,c)
        if self.mode=="CNN":
            return self.net(cond)
        z=torch.cat([eps,-eps])
        cond=cond.repeat(2,1,1,1)
        for i in range(4):
            v=self.net(torch.cat([cond,z,torch.full_like(z[:,:1],i/4)],1))
            z=z+.25*v
        a,b=z.chunk(2)
        return (a+b)/2


def features(x,p,shifted):
    m,n=constraints(x,p)
    def rms(u):
        return u.square().mean((1,2,3)).sqrt()
    def edge(u):
        return rms(u-u.roll(1,-2))+rms(u.diff(dim=-1))
    return torch.stack([m,n.sqrt(),rms(p-x),edge(p)-edge(x),rms(p-shifted)],1)


def fit_gate(x,p,other,corrected,y):
    # Estimate one-step improvement from state features. Fit on train only.
    f=features(x,p,other)
    gain=(p-y).square().mean((1,2,3))-(corrected-y).square().mean((1,2,3))
    mu=f.mean(0)
    sd=f.std(0).clamp_min(1e-6)
    z=(f-mu)/sd
    w=torch.linalg.solve(z.T@z+0.05*len(z)*torch.eye(z.size(1)),z.T@(gain-gain.mean()))
    return dict(mu=mu,sd=sd,w=w,b=gain.mean())


def advanced_risk(x,p,other,gate):
    f=features(x,p,other)
    return (f-gate["mu"])/gate["sd"]@gate["w"]+gate["b"]


def predict(wm,head,x,no_latent=False):
    z=x.new_zeros(len(x),128,4,12) if no_latent else encode(wm,x)
    return head(x,z)


def shifted_prediction(wm,head,x):
    return predict(wm,head,x.roll(8,-2)).roll(-8,-2)

