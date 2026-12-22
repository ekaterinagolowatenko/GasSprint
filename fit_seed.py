import sys
from study import *
if __name__=="__main__":
    torch.set_num_threads(3)
    seed=int(sys.argv[1])
    path=Path("base",str(seed))
    path.mkdir(exist_ok=True,parents=True)
    wm=backbone()
    train(wm,seed,path)
    calibrate(wm,restore(path),path)
