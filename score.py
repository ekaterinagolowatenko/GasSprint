from flow import *
from model import constraints
import math
names=["Persistence","WM","PGFM","NoLatent","S1","M5","B1","B5","Latent","M5Latent","M5PGFM","ResetWM","ResetM5"]
native_names=["Persistence","WM","PGFM","M5","M5Latent","M5PGFM"]
def make(seed,k):
    src=Path("base",str(seed))
    path=Path("runs",str(seed))
    b={"WM":"head","PGFM":"head","NoLatent":"blind","Latent":"head","M5Latent":"M5","M5PGFM":"M5","ResetWM":"head","ResetM5":"M5"}.get(k,k)
    h=head(seed,b)
    flow=None
    s=0
    if k=="PGFM":
        flow=Correction("PGFM")
        flow.load_state_dict(load(src/"PGFM.pt"))
        s=json.loads((src/"config.json").read_text())["scale"]
    elif k in ["M5PGFM","Latent","M5Latent"]:
        flow=Correction("PGFM") if k=="M5PGFM" else LatentFM()
        flow.load_state_dict(load(path/(k+".pt")))
        d=json.loads((path/(k+".json")).read_text())
        s=float(min(d,key=d.get))
    return h,flow.eval() if flow else None,s,b in ("blind","B1","B5")


def ranking(y):
    rho=y[:,0]
    dx=(rho.roll(-1,1)-rho.roll(1,1))*.5
    dy=torch.gradient(rho,dim=2)[0]
    return (dx.square()+dy.square()).flatten(1).argsort(1,descending=True)


def metrics(seq,out,order):
    y=seq[1:]
    diff=(out-y)
    mse=diff.square().mean(1).flatten(1)
    err=mse.mean(1).sqrt()
    rank=mse.gather(1,order)
    count=rank.size(1)
    local=rank[:,:count//4].mean(1).sqrt()
    bg=rank[:,count//4:].mean(1).sqrt()
    # prediction error = true change + predicted change - 2*alignment
    change=out-seq[0]
    truth=y-seq[0]
    a=float(truth.square().mean())
    b=float(change.square().mean())
    cross=float((change*truth).mean())
    assert abs(float(mse.mean())-a-b+2*cross)<2e-5*max(1,b)
    assert torch.allclose(.25*local.square()+.75*bg.square(),err.square(),rtol=1e-5,atol=1e-6)
    row=dict(rmse=float(mse.mean().sqrt()),h1=float(err[0]),h10=float(err[9]),h50=float(err[-1]),
             front=float(local.square().mean().sqrt()),background=float(bg.square().mean().sqrt()),
             top10=float(rank[:,:round(.1*count)].mean().sqrt()),top40=float(rank[:,:round(.4*count)].mean().sqrt()),
             true_mse=a,move_mse=b,twice_dot=2*cross,excess=b-2*cross,ratio=math.sqrt(b/a),
             cosine=cross/math.sqrt(a*b) if b else 0)
    for k,v in zip(["rho","pressure","vx","vy"],diff.square().mean((0,2,3)).sqrt()):
        row[k]=float(v)
    return row, list(zip(err.tolist(),local.tolist(),bg.tolist()))


@torch.no_grad()
def evaluate(seed,native):
    wm=backbone()
    path=Path("runs",str(seed))
    rows=[]
    curves=[]
    cases=native_names if native else names
    nets={k:make(seed,k) for k in cases if k!="Persistence"}
    for i,tc in enumerate(cs):
        orig=load(f"data/test_{tc}_0.pt")
        small=(orig-MU)/SD
        seq=(load(f"native/{tc}.pt")-MU)/SD if native else small
        if native:torch.testing.assert_close(F.avg_pool2d(seq,4),small,atol=1e-5,rtol=1e-5)
        c=torch.tensor([float(tc)]).log10()
        levels=[("native",seq,ranking(seq[1:])),("pooled",small,ranking(small[1:]))] if native else [("coarse",seq,ranking(seq[1:]))]
        for k in cases:
            if k=="Persistence":out=seq[:1].expand_as(seq[1:])
            else:
                h,net,s,blind=nets[k]
                out=rollout(wm,h,seq[:1],c,net,s,blind,seq[None] if k.startswith("Reset") else None)[0]
            for res,obs,order in levels:
                pred=F.avg_pool2d(out,4) if res=="pooled" else out
                meta=dict(seed=seed,tc=tc,group="ID" if i<3 else "OOD",model=k,res=res)
                if k=="Persistence": pred=obs[:1].expand_as(obs[1:])
                r,trace=metrics(obs,pred,order)
                prev=obs[:-1] if k.startswith("Reset") else torch.cat([obs[:1],pred[:-1]])
                m,n=constraints(prev,pred)
                rows.append(dict(**meta,**r,mass=float(m.mean()),negative=float(n.mean())))
                curves.extend(dict(**meta,h=j+1,rmse=v,front=l,background=b) for j,(v,l,b) in enumerate(trace))
        print(seed,tc,flush=True)
        suffix="native" if native else "coarse"
        savecsv(path/(suffix+".csv"),rows)
        savecsv(path/(suffix+"_steps.csv"),curves)

if __name__=="__main__":
    torch.set_num_threads(3)
    evaluate(int(sys.argv[1]),False)

