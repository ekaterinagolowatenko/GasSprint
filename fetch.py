from pathlib import Path
import subprocess,concurrent.futures as cf, time,sys
import torch,numpy as np
torch.set_num_threads(2)
root="https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_2D/resolve/2ee7756575ff6f90981d0308cbcb6a2ab5995bdc/data/"
ID=["0.10","0.32","1.00"]
OOD=["0.03","0.18","3.16"]
def get(args):
    group,tc,i,field,start,length=args
    name=f"{group}_{tc}_{i}_{field}"
    tmp=Path("parts",name+".raw")
    final=tmp.with_suffix(".pt")
    if final.exists(): return
    uri=root+f"{group}/turbulent_radiative_layer_tcool_{tc}.hdf5"
    for retry in range(5):
        used=tmp.stat().st_size if tmp.exists() else 0
        if used==length: break
        req=tmp.with_suffix(".part")
        rc=subprocess.run(["curl.exe","-fsSL","--connect-timeout","30","--speed-limit","8000","--speed-time","50","--max-time","360","--range",f"{start+used}-{start+length-1}",uri+f"?section={name}-{used}","-o",str(req),"-w","%{http_code}"],capture_output=True)
        if rc.stdout==b"206" and req.exists() and req.stat().st_size<=length-used:
            with tmp.open("ab") as f: f.write(req.read_bytes())
        else: print(name,rc.stdout,rc.stderr[:100],flush=True);time.sleep(2)
    if not tmp.exists() or tmp.stat().st_size!=length: raise ValueError(name)
    a=np.fromfile(tmp,dtype="<f4").reshape(-1,128,384,2 if field=="v" else 1)
    x=torch.from_numpy(a).permute(0,3,1,2).contiguous()
    assert torch.isfinite(x).all() and (field=="v" or x.min()>0)
    torch.save(torch.nn.functional.avg_pool2d(x,4),final)
    print("ok",name,flush=True)
def tasks(n):
    queue=[]
    for group,tc,i in [("train",c,k) for k in range(n) for c in ID]+[("valid",c,0) for c in ID]+[("test",c,0) for c in ID+OOD]:
        key=f"{group}_{tc}_{i}"
        out=Path("data",key+".pt")
        if out.exists(): continue
        training=group=="train"
        offsets=[16777216,176160768,335544320] if training else [16777216,41943040,67108864]
        for field,off,m in zip("rpv",offsets,[1,1,2]):
            frame=128*384*4*m
            start=off+frame*(101*i+(0 if training else 50))
            queue.append((group,tc,i,field,start,frame*(101 if training else 51)))
    return queue
def merge():
    for path in Path("parts").glob("*_r.pt"):
        base=path.stem[:-1]
        src=[Path("parts",base+k+".pt") for k in "rpv"]
        if all(p.exists() for p in src):
            torch.save(torch.cat([torch.load(p,weights_only=True) for p in src],1),Path("data",base[:-1]+".pt"))
if __name__=="__main__":
    for d in ("data","parts"): Path(d).mkdir(exist_ok=True)
    jobs=tasks(int(sys.argv[1]))
    jobs.sort(key=lambda t:(t[2],t[-1]))
    with cf.ThreadPoolExecutor(12) as pool:
        for fut in cf.as_completed([pool.submit(get,j) for j in jobs]):
            try: fut.result()
            except Exception as e: print(e,flush=True)
    merge()
