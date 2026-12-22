"""Frozen Spatial JEPA + supervised field head + conditional residual flow."""
import torch
from torch import nn
import torch.nn.functional as F
from jepa import JEPA

MU=torch.tensor([34.847,.94475,.0061707,-.024651]).view(1,4,1,1)
SD=torch.tensor([44.284,.060970,.041764,.040095]).view(1,4,1,1)


def load(name):
    x=torch.load(name+".pt",weights_only=True)
    return (x-MU)/SD


def physical(x):
    return x*SD+MU


def backbone():
    model=JEPA(4)
    ck=torch.load("jepa_ep0099.pt",map_location="cpu",weights_only=True)
    assert ck["args"]["n_input"]==1
    model.load_state_dict(ck["model"],strict=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def encode(model,x):
    return model.predictor(model.online_encoder(physical(x)))


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.latent=nn.Sequential(nn.BatchNorm2d(128),nn.Conv2d(128,12,1),nn.SiLU())
        self.decode=nn.Sequential(nn.Conv2d(16,24,3,padding=1),nn.SiLU(),
                                  nn.Conv2d(24,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,4,1))

    def forward(self,x,z):
        features=F.interpolate(self.latent(z),size=x.shape[-2:],mode="bilinear")
        proposal=self.decode(torch.cat([x,features],1))
        return 0.5*x+1.5*torch.tanh(proposal/3)


def constraints(x,y):
    # Integrated continuity, periodic x. The y faces are open.
    a,b=physical(x),physical(y)
    def outward(u):
        flux=u[:,0]*u[:,3]
        return (flux[:,:,-1]-flux[:,:,0]).mean(-1)
    mass=(b[:,0]-a[:,0]).mean((1,2))+1.597033/6*(outward(a)+outward(b))
    neg=F.relu(-b[:,:2]/SD[:,:2]).square().mean((1,2,3))
    return mass.abs()/34.847,neg


class Flow(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(13,24,3,padding=1),nn.SiLU(),
                               nn.Conv2d(24,24,3,padding=1),nn.SiLU(),
                               nn.Conv2d(24,4,1))

    def forward(self,x,p,z,t):
        time=torch.ones_like(x[:,:1])*t
        return self.net(torch.cat([x,p,z,time],1))

    def loss(self,x,p,y,guided):
        residual=y-p
        t=torch.rand(len(x),1,1,1)
        origin=.15*torch.randn_like(p)
        z=origin.lerp(residual,t)
        velocity=self(x,p,z,t)
        loss=F.mse_loss(velocity,residual-origin)
        if guided:
            mass,neg=constraints(x,p+z+(1-t)*velocity)
            loss=loss+2*mass.square().mean()+2*neg.mean()
        return loss

    def correct(self,x,p,eps):
        # Paired antithetic samples, four Euler steps, no noise in data.
        a,b=x.repeat(2,1,1,1),p.repeat(2,1,1,1)
        z=torch.cat([eps,-eps])
        for i in range(4):
            z=z+.25*self(a,b,z,i/4)
        return p+torch.stack(z.chunk(2)).mean(0)

