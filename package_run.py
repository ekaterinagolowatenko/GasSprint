from pathlib import Path
import zipfile,hashlib
files=[Path(p) for p in "README.md PROTOCOL.md RESULTS.md diagnosis.png raw.csv summary.csv core.py model.py methods.py flow.py batch.py native_data.py score.py original.py stats.py chart.py verify.py checks.log requirements.txt jepa.py jepa_ep0099.pt stats.yaml MODEL_CARD.md LICENSE-APACHE.txt".split()]
for d in ["runs","base","data","native"]:
    files.extend(sorted(p for p in Path(d).rglob("*") if p.is_file()))
Path("SHA256.txt").write_text("".join(hashlib.sha256(p.read_bytes()).hexdigest()+"  "+p.as_posix()+"\n" for p in files))
archive=Path("../Dynamics.zip")
with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for p in files+[Path("SHA256.txt")]:
        z.write(p,"Dynamics/"+p.as_posix())
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    print(len(z.namelist()),archive.stat().st_size)
