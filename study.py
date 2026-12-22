"""GasStudy, run in this directory. Study protocol in PROTOCOL.md."""
import argparse, csv, json, time, hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
from model import MU, SD, Head, backbone, constraints, encode
from methods import Correction, predict, shifted_prediction, fit_gate, advanced_risk
from fetch import ID, OOD

SEEDS=[42,123,2026]
MODES=["CNN","FM","Mass","Pos","PGFM","NoTime"]
TEST=["Persistence","NoLatent","WM"]+MODES+["Gate","GatePlus"]
SCALES=[.10,.25,.50,1.]
torch.set_num_threads(4)


def read(split,n=3,root=Path("data")):
    levels=ID+OOD if split=="test" else ID
    pairs=[(tc,i) for tc in levels for i in range(n if split=="train" else 1)]
    a=torch.stack([torch.load(root/f"{split}_{tc}_{i}.pt",weights_only=True) for tc,i in pairs])
    assert a.shape==(len(pairs),101 if split=="train" else 51,4,32,96)
    assert a.isfinite().all() and a[:,:,:2].min()>0
    return (a-MU)/SD,torch.tensor([float(tc) for tc,i in pairs]).log10()


def audit():
    rows=[]
    seen=set()
    for split in ("train","valid","test"):
        data,c=read(split)
        for i,s in enumerate(data):
            key=hashlib.sha256(s[-51:].numpy().tobytes()).hexdigest()
            assert key not in seen
            seen.add(key)
            m,n=constraints(s[:-1],s[1:])
            rows.append(dict(split=split,tcool=round(10**float(c[i]),2),index=i%3 if split=="train" else 0,
                            frames=len(s),ref_mass=float(m.mean()),ref_neg=float(n.mean()),
                            density=float((s[:,0]*SD[0,0]+MU[0,0]).mean()),fingerprint=key))
    save_csv("audit.csv",rows)


def save_csv(path,rows):
    with open(path,"w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def optimize(net,loss,size,iters):
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,iters,eta_min=.0002)
    for i in range(iters):
        obj=loss(torch.randint(size,(8,)))
        if not obj.isfinite(): raise ValueError(f"nonfinite loss {i}")
        opt.zero_grad()
        obj.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        sch.step()
    print("loss",float(obj.detach()),flush=True)
    return net.requires_grad_(False).eval()


@torch.no_grad()
def run(wm,head,start,c,flow=None,scale=1.,kind="WM",gate=None,tau=None):
    x=start
    out=[]
    calls=[]
    risks=[]
    g=torch.Generator().manual_seed(941)
    # Same antithetic source for each trajectory, invariant to batch composition.
    eps=torch.randn(50,1,*x.shape[1:],generator=g)*.15
    begin=time.perf_counter()
    for noise in eps:
        p=x if kind=="Persistence" else predict(wm,head,x,kind=="NoLatent")
        score=x.new_zeros(len(x))
        if kind=="Gate":
            m,n=constraints(x,p)
            score=m+n.sqrt()
        elif kind=="GatePlus":
            score=advanced_risk(x,p,shifted_prediction(wm,head,x),gate)
        active=score>tau if tau is not None else torch.full_like(score,flow is not None,dtype=torch.bool)
        if flow is not None and active.any():
            d=flow.delta(x[active],p[active],c[active],noise.expand_as(x)[active])
            p[active]=p[active]+scale*d
        calls.append(active)
        risks.append(score)
        out.append(p)
        x=p
    elapsed=time.perf_counter()-begin
    out=torch.stack(out,1)
    if not torch.isfinite(out).all(): raise ValueError(f"nonfinite rollout {kind}")
    return out,torch.stack(calls,1),torch.stack(risks,1),elapsed


def segments(wm,h,data,c):
    cuts=torch.cat([data[:,:51],data[:,50:]])
    times=c.repeat(2)
    pred=run(wm,h,cuts[:,0],times)[0]
    prev=torch.cat([cuts[:,:1],pred[:,:-1]],1)
    return prev.flatten(0,1),pred.flatten(0,1),cuts[:,1:].flatten(0,1),times.repeat_interleave(50)


def train(wm,seed,path,quick=False):
    data,c=read("train",1 if quick else 3)
    x=data[:,:-1].flatten(0,1)
    y=data[:,1:].flatten(0,1)
    z=torch.cat([encode(wm,u) for u in x.split(8)])
    for key in ["head","blind"]:
        torch.manual_seed(seed)
        h=Head()
        inp=z if key=="head" else torch.zeros_like(z)
        print(seed,key,flush=True)
        optimize(h,lambda j:F.mse_loss(h(x[j],inp[j]),y[j]),len(x),3 if quick else 450)
        torch.save(h.state_dict(),path/(key+".pt"))
        if key=="head": head=h
    del x,y,z,inp
    a,p,b,t=segments(wm,head,data,c)
    print("rollout RMS",float((p-b).square().mean().sqrt()),flush=True)
    for key in MODES:
        torch.manual_seed(seed)
        net=Correction(key)
        print(seed,key,flush=True)
        optimize(net,lambda j:net.loss(a[j],p[j],b[j],t[j]),len(a),3 if quick else 500)
        torch.save(net.state_dict(),path/(key+".pt"))


def restore(path):
    nets={}
    for k in ["head","blind"]+MODES:
        net=Correction(k) if k in MODES else Head()
        net.load_state_dict(torch.load(path/(k+".pt"),weights_only=True))
        nets[k]=net.eval().requires_grad_(False)
    return nets


@torch.no_grad()
def calibrate(wm,nets,path,quick=False):
    val,c=read("valid")
    head=nets["head"]
    trials=[]
    def measure(kind,flow,scale,gate=None,tau=None):
        out,calls,_,_=run(wm,head,val[:,0],c,flow,scale,kind,gate,tau)
        rmse=float((out-val[:,1:]).square().mean((1,2,3,4)).sqrt().mean())
        row=dict(kind=kind,scale=scale,tau=tau,rmse=rmse,calls=float(calls.sum(1).float().mean()))
        trials.append(row)
        return row
    scores={k:[measure(k,nets[k],s)["rmse"] for s in SCALES] for k in ("FM","PGFM","CNN")}
    scale=min(SCALES,key=lambda s:sum(scores[k][SCALES.index(s)] for k in ("FM","PGFM")))
    cnn_scale=SCALES[scores["CNN"].index(min(scores["CNN"]))]
    x,p,y,t=segments(wm,head,*read("train",1 if quick else 3))
    other=torch.cat([shifted_prediction(wm,head,u) for u in x.split(8)])
    eps=torch.randn(x.shape,generator=torch.Generator().manual_seed(208))*.15
    corr=p+scale*torch.cat([nets["PGFM"].delta(*u) for u in zip(*(a.split(8) for a in [x,p,t,eps]))])
    gate=fit_gate(x,p,other,corr,y)
    config=dict(scale=scale,cnn_scale=cnn_scale)
    for kind in ["Gate","GatePlus"]:
        score=run(wm,head,val[:,0],c,kind=kind,gate=gate)[2]
        thresholds=sorted(set([float(score.quantile(q)) for q in [.1,.25,.4,.5,.6,.75,.9,1.]]))
        choices=[measure(kind,nets["PGFM"],scale,gate,r) for r in thresholds]
        best=min((r for r in choices if r["calls"]<=25),key=lambda r:(r["rmse"],r["calls"]))
        config[kind]=best["tau"]
    torch.save(gate,path/"gate.pt")
    (path/"config.json").write_text(json.dumps(config,indent=2))
    save_csv(path/"validation.csv",trials)
    print("validation",config,flush=True)

@torch.no_grad()
def evaluate(wm,nets,path,seed,noise=False):
    data,c=read("test")
    truth=data[:,1:]
    start=data[:,0]
    if noise:
        start=start+.01*torch.randn(start.shape,generator=torch.Generator().manual_seed(seed+5000))
    cfg=json.loads((path/"config.json").read_text())
    gate=torch.load(path/"gate.pt",weights_only=True)
    records=[]
    curves=[]
    fields={}
    times={}
    for key in TEST:
        head=nets["blind" if key=="NoLatent" else "head"]
        flow=nets.get("PGFM" if key.startswith("Gate") else key)
        scale=cfg["cnn_scale" if key=="CNN" else "scale"]
        out,calls,risks,sec=run(wm,head,start,c,flow,scale,key,gate,cfg.get(key))
        times[key]=sec
        before=torch.cat([start[:,None],out[:,:-1]],1)
        m,n=[v.view(len(start),50) for v in constraints(before.flatten(0,1),out.flatten(0,1))]
        diff=out-truth
        err=diff.square().mean((2,3,4)).sqrt()
        if key=="WM": ref=(err,m)
        fields[key]=out[:,-1,0]*SD[0,0]+MU[0,0]
        for j,tc in enumerate(ID+OOD):
            row=dict(seed=seed,group="ID" if tc in ID else "OOD",tc=tc,method=key,
                rmse=float(err[j].square().mean().sqrt()),mae=float(diff[j].abs().mean()),
                h1=float(err[j,0]),h10=float(err[j,9]),h50=float(err[j,49]),
                mass=float(m[j].mean()),negative=float(n[j].mean()),calls=int(calls[j].sum()),
                tradeoff=int(((err[j]>ref[0][j])&(m[j]<ref[1][j])).sum()) if flow else "")
            for channel,number in zip(("rho","pressure","vx","vy"),diff[j].square().mean((0,2,3)).sqrt()):
                row[channel]=float(number)
            records.append(row)
            if not noise:
                curves.extend(dict(seed=seed,tc=tc,method=key,h=i+1,rmse=float(err[j,i]),
                    mass=float(m[j,i]),call=int(calls[j,i]),risk=float(risks[j,i])) for i in range(50))
    if not noise:
        fields["Truth"]=truth[:,-1,0]*SD[0,0]+MU[0,0]
        torch.save(fields,path/"density.pt")
        save_csv(path/"curves.csv",curves)
        save_csv(path/"timing.csv",[dict(method=k,seconds=v,seed=seed) for k,v in times.items()])
    save_csv(path/("noise.csv" if noise else "scores.csv"),records)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,choices=SEEDS)
    parser.add_argument("--eval",action="store_true")
    parser.add_argument("--quick",action="store_true")
    args=parser.parse_args()
    if not args.quick: audit()
    wm=backbone()
    for seed in ([args.seed] if args.seed else SEEDS):
        path=Path("smoke" if args.quick else "runs",str(seed))
        path.mkdir(parents=True,exist_ok=True)
        if not args.eval: train(wm,seed,path,args.quick)
        nets=restore(path)
        if not args.eval: calibrate(wm,nets,path,args.quick)
        for noisy in [False,True]:
            evaluate(wm,nets,path,seed,noisy)
        print("done",seed,flush=True)
