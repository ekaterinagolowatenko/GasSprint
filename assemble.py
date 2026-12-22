from score import *
import time
def ensure(tc):
    out=Path(f"native/{tc}.pt")
    if not out.exists():
        parts=[Path(f"pieces/{tc}_{i}.bin") for i in range(3)]
        for attempt in range(240):
            if all(p.exists() and p.stat().st_size==51*128*384*4*(1+(i==2)) for i,p in enumerate(parts)):break
            time.sleep(3)
        else: raise TimeoutError(tc)
        x=torch.cat([torch.from_file(str(p),size=51*128*384*(1+(i==2))).reshape(51,128,384,-1) for i,p in enumerate(parts)],-1)
        torch.save(x.permute(0,3,1,2).contiguous(),out)
    raw=load(out)
    torch.testing.assert_close(F.avg_pool2d(raw,4),load(f"data/test_{tc}_0.pt"),atol=1e-5,rtol=1e-6)
    print(tc,"verified",flush=True)
if __name__=="__main__":
    torch.set_num_threads(2)
    for tc in ["0.32","0.03","3.16","1.00","0.10","0.18"]:ensure(tc)
