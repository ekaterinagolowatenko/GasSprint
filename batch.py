import subprocess,sys,concurrent.futures as cf
from pathlib import Path
def run(seed):
    with open(f"{sys.argv[1]}_{seed}.log","w") as log:
        subprocess.run([sys.executable,"-u",sys.argv[1]+".py",str(seed)],stdout=log,stderr=subprocess.STDOUT,check=True)
with cf.ThreadPoolExecutor(3) as pool:list(pool.map(run,[42,123,2026]))
