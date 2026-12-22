import statistics as st,csv,sys
from pathlib import Path
seeds=['42','123','2026']
levels=['0.10','0.32','1.00','0.03','0.18','3.16']
def read(name):
    return [r for s in seeds for r in csv.DictReader(open("runs/"+s+"/"+name+".csv"))]
def save(path,rows):
    with open(path,"w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def aggregate(rows):
    out=[]
    for res in dict.fromkeys(r['res'] for r in rows):
        sub=[r for r in rows if r['res']==res]
        for group in ['All','ID','OOD']+levels:
            for key in dict.fromkeys(r['model'] for r in sub):
                a=[r for r in sub if r['model']==key and group in ('All',r['group'],r['tc'])]
                b=dict(res=res,group=group,model=key)
                for k in list(rows[0])[5:]:
                    vals=[st.mean(float(r[k]) for r in a if r['seed']==s) for s in seeds]
                    b[k]=st.mean(vals)
                    if k in ['rmse','front','h50']: b[k+'_sd']=st.stdev(vals)
                b['wins']=sum(float(r['excess'])<0 for r in a)
                out.append(b)
    return out
if __name__=="__main__":
    raw=read("coarse")
    if "full" in sys.argv:raw+=read("native")
    summary=aggregate(raw)
    save("raw.csv",raw)
    save("summary.csv",summary)
    for r in summary:
        if r["group"]=="All":
            print(r['res'],r['model'],*(round(r[k],3) for k in ["rmse","rmse_sd","front","background","h50","ratio","cosine","wins"]))
