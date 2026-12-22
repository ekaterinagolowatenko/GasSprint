import math
from stats import *
from flow import *
from score import make,ranking,metrics

def check():
    torch.set_num_threads(3)
    for tc in cs:
        raw=load(f"native/{tc}.pt")
        assert raw.shape==(51,4,128,384) and torch.isfinite(raw).all()
        torch.testing.assert_close(F.avg_pool2d(raw,4),load(f"data/test_{tc}_0.pt"),atol=1e-5,rtol=1e-6)
    print("All 6 native inputs and targets match the source of the coarse test by block averaging.")
    rows=read('coarse')+read('native')
    traces=read('coarse_steps')+read('native_steps')
    assert len(rows)==450 and len(traces)==22500
    keys=["seed","tc","model","res"]
    grouping={}
    for t in traces:
        grouping.setdefault(tuple(t[j] for j in keys),[]).append(t)
    assert len(grouping)==len(rows)
    for r in rows:
        a=grouping[tuple(r[j] for j in keys)]
        assert [int(t["h"]) for t in a]==list(range(1,51))
        for col in ("rmse","front","background"):
            assert math.isclose(st.mean(float(t[col])**2 for t in a),float(r[col])**2,rel_tol=2e-6)
        assert abs(float(r["rmse"])**2-float(r["true_mse"])-float(r["excess"]))<1e-4*max(1,float(r["rmse"])**2)
    print("All trajectory metrics, local masks and decomposition verified.")
    wm=backbone()
    assert not any(p.requires_grad for p in wm.parameters())
    test,c=data("test")
    for seed in seeds:
        for k in ["M5Latent","M5PGFM"]:
            h,net,s,b=make(seed,k)
            out=rollout(wm,h,test[:1,0],c[:1],net,s,b)
            r=next(r for r in rows if r["seed"]==str(seed) and r["model"]==k and r["tc"]==cs[0] and r["res"]=="coarse")
            assert math.isclose(float((out-test[:1,1:]).square().mean().sqrt()),float(r["rmse"]),rel_tol=1e-5)
    print("Repeated inference with both new correctors matches first test for all three seeds.")

if __name__=="__main__":check()

