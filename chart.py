from stats import *
from PIL import Image,ImageDraw,ImageFont
import math
raw=read("coarse")
series=read("coarse_steps")
im=Image.new("RGB",(1500,1030),"#f6f7fa")
d=ImageDraw.Draw(im)
def text(x,y,s,size=22,color="#16334b",bold=False,anchor="la"):
    for f in (["arialbd.ttf","DejaVuSans-Bold.ttf"] if bold else ["arial.ttf","DejaVuSans.ttf"]):
        try:font=ImageFont.truetype(f,size);break
        except OSError:font=ImageFont.load_default(size)
    d.text((x,y),s,font=font,fill=color,anchor=anchor)
def num(x):return f"{x:.3f}".replace(".",",")
text(60,40,"Когда прогноз точнее повтора первого кадра?",44,bold=True)
text(60,108,"Сетка 32 × 96    /    6 режимов охлаждения    /    3 запуска    /    Ниже — точнее",25,"#486579")
d.rounded_rectangle((50,168,1450,650),20,"white")
colors={"WM":"#c5502d","PGFM":"#7861aa","M5Latent":"#008477","Persistence":"#132e4a"}
titles=["JEPA + декодер","Прежний PGFM","5 шагов + латентный FM","Повтор кадра"]
x=lambda h:145+(h-1)*1235/49
y=lambda v:582-v*205
for j in range(5):
    v=j*.4
    d.line((145,y(v),1380,y(v)),"#dce4ec",2)
    text(126,y(v),f"{v:.1f}".replace(".",","),20,anchor="rm")
for i in [1,5,10,15,20,25,30,35,40,45,50]:text(x(i),605,str(i),20,anchor="ma")
text(80,190,"RMSE",20,bold=True)
for k,label,left in zip(colors,titles,[194,462,740,1130]):
    color=colors[k]
    d.line((left,202,left+36,202),color,6)
    text(left+48,190,label,21,color,True)
    points=[]
    for h in range(1,51):
        value=st.mean(float(r['rmse']) for r in series if r['model']==k and int(r['h'])==h)
        points.append((x(h),y(value)))
    d.line(points,color,5,joint="curve")
    a,b=points[-1]
    d.ellipse((a-6,b-6,a+6,b+6),fill=color)
text(60,688,"Вклад двух областей в разницу MSE с повтором кадра",32,bold=True)
text(60,741,"Отрицательное значение означает выигрыш. Вклады учитывают площадь и складываются.",22,"#486579")
for pos,label in zip([60,665,1050,1390],["Метод","Граница · 25%","Остальные ячейки · 75%","Сумма"]):
    text(pos,794,label,22,bold=True,anchor="la" if pos==60 else "ra")
def part(k,key):
    return st.mean(float(r[key])**2 for r in raw if r["model"]==k)
for i,(k,label) in enumerate(zip(colors,titles)):
    if k=="Persistence":continue
    ys=847+i*52
    text(60,ys,label,24,colors[k],True)
    a,b=[w*(part(k,key)-part("Persistence",key)) for w,key in [(.25,"front"),(.75,"background")]]
    for val,pos in zip([a,b,a+b],[665,1050,1390]):
        text(pos,ys,f"{val:+.3f}".replace(".",","),24,"#008477" if val<0 else "#b04426",True,"ra")
im.save("diagnosis.png")
im.resize((825,566)).save("preview.png")
