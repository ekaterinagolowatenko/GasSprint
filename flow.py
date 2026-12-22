from core import *

class LatentFM(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu",torch.zeros(1,128,1,1))
        self.register_buffer("sd",torch.ones(1,128,1,1))
        self.register_buffer("rs",torch.ones(1,128,1,1))
        self.net=nn.Sequential(nn.Conv2d(262,64,1),nn.SiLU(),nn.Conv2d(64,64,3,padding=1),nn.SiLU(),nn.Conv2d(64,128,1))

    def v(self,x,z,c,q,t):
        ctx=torch.cat([(z-self.mu)/self.sd,F.avg_pool2d(x,8),q,
                       c[:,None,None,None].expand_as(z[:,:1]),t.expand_as(z[:,:1])],1)
        return self.net(ctx)

    def loss(self,h,x,z,c,target):
        r=(target-z)/self.rs
        t=torch.rand(len(x),1,1,1)
        noise=.15*torch.randn_like(r)
        q=noise.lerp(r,t)
        v=self.v(x,z,c,q,t)
        y=h(x,z+self.rs*(q+(1-t)*v))
        m,n=constraints(x,y)
        return F.mse_loss(v,r-noise)+2*m.square().mean()+2*n.mean()

    def delta(self,x,z,c,eps):
        q=torch.cat([eps,-eps])
        a,b,d=x.repeat(2,1,1,1),z.repeat(2,1,1,1),c.repeat(2)
        for i in range(4): q=q+.25*self.v(a,b,d,q,torch.tensor(i/4))
        return self.rs*torch.stack(q.chunk(2)).mean(0)

@torch.no_grad()
def rollout(wm,h,start,c,net=None,scale=0,blind=False,truth=None):
    rng=torch.Generator().manual_seed(941)
    x=start
    out=[]
    for i in range(50):
        if truth is not None:x=truth[:,i]
        z=latent(wm,x,blind)
        if isinstance(net,LatentFM):
            eps=torch.randn(1,*z.shape[1:],generator=rng).expand_as(z)*.15
            z=z+scale*net.delta(x,z,c,eps)
        p=h(x,z)
        if isinstance(net,Correction):
            eps=torch.randn(1,*p.shape[1:],generator=rng).expand_as(p)*.15
            p=p+scale*net.delta(x,p,c,eps)
        out.append(p)
        x=p
    pred=torch.stack(out,1)
    assert pred.isfinite().all()
    return pred

def fit(wm,seed,base,field,name):
    h=head(seed,base)
    data0,t=data("train")
    seq=torch.cat([data0[:,:51],data0[:,50:]])
    c=t.repeat(2)
    pred=rollout(wm,h,seq[:,0],c)
    x=torch.cat([seq[:,:1],pred[:,:-1]],1).flatten(0,1)
    y=seq[:,1:].flatten(0,1)
    p=pred.flatten(0,1)
    time=c.repeat_interleave(50)
    torch.manual_seed(seed)
    net=Correction("PGFM") if field else LatentFM()
    if not field:
        z=torch.cat([latent(wm,a) for a in x.split(12)])
        target=torch.cat([wm.target_encoder(physical(b)) for b in y.split(12)])
        net.mu=z.mean((0,2,3),keepdim=True)
        net.sd=z.std((0,2,3),keepdim=True).clamp_min(.001)
        net.rs=(target-z).square().mean((0,2,3),keepdim=True).sqrt().clamp_min(.001)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,500,eta_min=.0002)
    for it in range(500):
        j=torch.randint(len(x),(8,))
        obj=net.loss(x[j],p[j],y[j],time[j]) if field else net.loss(h,x[j],z[j],time[j],target[j])
        assert obj.isfinite()
        opt.zero_grad()
        obj.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        sch.step()
    path=Path("runs",str(seed))
    torch.save(net.state_dict(),path/(name+".pt"))
    val,tc=data("valid")
    net.eval()
    scores={}
    for s in [.1,.25,.5,1.]:
        diff=rollout(wm,h,val[:,0],tc,net,s)-val[:,1:]
        scores[s]=float(diff.square().mean((1,2,3,4)).sqrt().mean())
    print(name,scores,flush=True)
    (path/(name+".json")).write_text(json.dumps(scores,indent=2))

if __name__=="__main__":
    torch.set_num_threads(3)
    wm=backbone()
    for b,f,k in [("head",False,"Latent"),("M5",False,"M5Latent"),("M5",True,"M5PGFM")]:
        fit(wm,int(sys.argv[1]),b,f,k)
