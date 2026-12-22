from pathlib import Path
import subprocess,concurrent.futures as cf
import torch,numpy as np,h5py
root="https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_2D/resolve/2ee7756575ff6f90981d0308cbcb6a2ab5995bdc/data/test/"
cs=["0.10","0.32","1.00","0.03","0.18","3.16"]
def download(job):
    tc,i=job
    size=128*384*4*(2 if i==2 else 1)
    off=[16777216,41943040,67108864][i]+50*size
    f=Path(f"pieces/{tc}_{i}.bin")
    if not f.exists() or f.stat().st_size!=size*51:
        uri=root+f"turbulent_radiative_layer_tcool_{tc}.hdf5?section=test_{tc}_0_{'rpv'[i]}-0"
        subprocess.run(["curl.exe","-fsSL","--retry","4","--range",f"{off}-{off+51*size-1}",uri,"-o",str(f)],check=True)
    assert f.stat().st_size==size*51
    print(tc,i,flush=True)
def prepare():
    torch.set_num_threads(2)
    Path('native').mkdir(exist_ok=True)
    Path('pieces').mkdir(exist_ok=True)
    todo=[]
    for c in cs:
        src=Path(f"../GasSprint/data_test_turbulent_radiative_layer_tcool_{c}.hdf5")
        if src.exists() and src.stat().st_size==109051904:
            with h5py.File(src,'r') as h:
                x=torch.cat([torch.from_numpy(h[k][0,50:]).reshape(51,128,384,-1) for k in ('t0_fields/density','t0_fields/pressure','t1_fields/velocity')],-1)
            torch.save(x.permute(0,3,1,2).contiguous(),f"native/{c}.pt")
        if not Path(f"native/{c}.pt").exists():todo.extend((c,i) for i in range(3))
    with cf.ThreadPoolExecutor(12) as pool:list(pool.map(download,todo))
    for c in cs:
        out=Path(f"native/{c}.pt")
        if not out.exists():
            x=torch.cat([torch.from_numpy(np.fromfile(f"pieces/{c}_{i}.bin",dtype="<f4").reshape(51,128,384,-1)) for i in range(3)],-1)
            torch.save(x.permute(0,3,1,2).contiguous(),out)
        coarse=torch.nn.functional.avg_pool2d(torch.load(out,weights_only=True),4)
        torch.testing.assert_close(coarse,torch.load(f"data/test_{c}_0.pt",weights_only=True),atol=1e-5,rtol=1e-6)
        print(c,"verified",flush=True)
if __name__=="__main__":prepare()
