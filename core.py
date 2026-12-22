from pathlib import Path
import torch, json, csv, sys
from torch import nn
import torch.nn.functional as F
from model import MU,SD,physical,backbone,Head,constraints
from methods import Correction
from native_data import cs

seeds=[42,123,2026]
def load(path):return torch.load(path,weights_only=True,map_location="cpu")
def data(split):
    pairs=[(tc,i) for tc in (cs if split=="test" else cs[:3]) for i in range(3 if split=="train" else 1)]
    a=torch.stack([load(f"data/{split}_{tc}_{i}.pt") for tc,i in pairs])
    return (a-MU)/SD,torch.tensor([float(tc) for tc,i in pairs]).log10()
def head(seed,name):
    net=Head()
    net.load_state_dict(load(f"{'base' if name in ['head','blind'] else 'runs'}/{seed}/{name}.pt"))
    return net.requires_grad_(False).eval()
def latent(wm,x,blind=False):
    if blind:return x.new_zeros(len(x),128,x.size(-2)//8,x.size(-1)//8)
    return wm.predictor(wm.online_encoder(physical(x)))
def savecsv(path,rows):
    with open(path,"w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)

def finetune(wm,seed,blind,horizon,dest):
    # Same starts, same updates, same five targets. One-step control uses teacher forcing.
    torch.manual_seed(seed)
    net=head(seed,"blind" if blind else "head").requires_grad_(True)
    train,_=data("train")
    opt=torch.optim.AdamW(net.parameters(),lr=0.0005)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,150,eta_min=.00005)
    for step in range(150):
        idx=torch.randint(9,(4,))
        start=torch.randint(96,(4,))
        frames=train[idx[:,None],start[:,None]+torch.arange(6)]
        if horizon==1:
            x=frames[:,:5].flatten(0,1)
            pred=net(x,latent(wm,x,blind))
            loss=F.mse_loss(pred,frames[:,1:].flatten(0,1))
        else:
            x=frames[:,0]
            preds=[]
            for j in range(5):
                x=net(x,latent(wm,x,blind))
                preds.append(x)
            loss=F.mse_loss(torch.stack(preds,1),frames[:,1:])
        assert loss.isfinite()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        sch.step()
        if step%50==49: print(dest,step+1,float(loss.detach()),flush=True)
    torch.save(net.state_dict(),dest)

if __name__=="__main__":
    torch.set_num_threads(3)
    seed=int(sys.argv[1])
    path=Path("runs",str(seed))
    path.mkdir(parents=True,exist_ok=True)
    wm=backbone()
    for name,b,h in [("M5",False,5),("S1",False,1),("B5",True,5),("B1",True,1)]:
        finetune(wm,seed,b,h,path/(name+".pt"))
