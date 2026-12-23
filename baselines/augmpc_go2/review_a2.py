"""Generate a standalone interactive trajectory review from audit_a2 outputs."""
import json
from pathlib import Path
import sys

HTML = """<!doctype html><html lang=zh><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Go2 · A2 平地导航</title>
<style>
body{margin:3% auto;padding:0 4%;max-width:1020px;background:#f5f7f8;color:#173751;font:16px/1.6 system-ui}
h1{font-size:26px;margin:.4em 0}main{display:grid;grid-template-columns:1fr 1fr;gap:18px}
section{background:white;border-radius:15px;padding:16px;box-shadow:0 2px 12px #1637510a}
select,button{font:inherit;border:1px solid #abc;border-radius:6px;padding:5px;background:white;color:#163751}
canvas{width:100%;display:block}input{width:100%;accent-color:#007f79}b{color:#007f79}
small{color:#566a7b}#info{min-height:74px} @media(max-width:700px){main{display:block}section{margin-bottom:15px}}
</style><header>GO2　/　HORIZON ILQR　/　A2</header>
<h1>无 RL 导航与预测误差</h1>
<p><select id="pick"></select></p>
<main><section>平面轨迹 · 米　<small>圆圈为 15 cm 到达区域</small>
<canvas id="map" width=700 height=700></canvas>
<small><b>实测轨迹</b>　<span style="color:#c5662c">累计预测增量</span>　箭头为机身朝向</small>
</section><section><div id="info"></div>
<p>水平速度 · m/s</p><canvas id="speed" width=700 height=240></canvas>
<small><b>实测速度</b>　<span style="color:#c5662c">下一拍预测速度</span>　灰线为 MPC 指令</small>
<p><span id="stamp"></span><input id="time" type=range min=0></p>
<div id="feet"></div><small>深色表示 30 ms 平均法向载荷大于 5 N。PhysX 合并小腿与足端刚体。</small></section></main>
<p>拖动时间条逐拍检查。累计预测增量从起点开始累加每拍预测的位移，不包含下一拍的实测位置校正。每个目标从同一初始姿态独立出发。</p>
<script>
const data=DATA, $=s=>document.getElementById(s), pick=$('pick'), time=$('time');
for(const k of Object.keys(data))pick.add(new Option(k,k));
function line(c,pts,color,w=2){
 c.beginPath();pts.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));c.lineWidth=w;c.strokeStyle=color;c.stroke()
}
function draw(){
 const {s,r}=data[pick.value],i=+time.value,t=r[i],c=$('map').getContext('2d'),v=$('speed').getContext('2d');
 const g=s.goal,teal='#007f79',orange='#c5662c',gray='#8e9eab';
 c.clearRect(0,0,700,700);v.clearRect(0,0,700,240);
 const span=Math.max(0.6,...r.flatMap(p=>p.slice(0,4).map(Math.abs)),...(g||[]).map(Math.abs));
 const scale=302/span,xy=(x,y)=>[350+x*scale,350-y*scale];
 c.font='18px system-ui';c.fillStyle=gray;
 let step=span>2?1:span>1?.5:.2;
 for(let j=-Math.floor(span/step);j<=Math.floor(span/step);j++){
 let a=j*step;
 for(let b of [true,false])line(c,b?[xy(a,-span),xy(a,span)]:[xy(-span,a),xy(span,a)],j?'#e4eaf0':gray);
 c.fillText(+a.toFixed(2),xy(a,0)[0]-8,677);c.fillText(+a.toFixed(2),3,xy(0,a)[1])
 }
 if(g){c.beginPath();c.arc(...xy(...g),.15*scale,0,2*Math.PI);c.fillStyle='#007f7918';c.fill();c.strokeStyle=teal;c.stroke()}
 line(c,r.map(p=>xy(p[0],p[1])),'#cee1e1',5);
 line(c,r.slice(0,i+1).map(p=>xy(p[2],p[3])),orange,4);
 line(c,r.slice(0,i+1).map(p=>xy(p[0],p[1])),teal,4);
 c.save();c.translate(...xy(t[0],t[1]));c.rotate(-t[4]);line(c,[[-10,-10],[14,0],[-10,10],[-5,0],[-10,-10]],'#163751',3);c.fillStyle='#163751';c.fill();c.restore();
 const max=Math.max(.15,...r.flatMap(p=>p.slice(5,8))), X=j=>56+620*j/r.length,Y=a=>214-190*a/max;
 v.font='18px system-ui';v.fillStyle=gray;
 for(const a of [0,max/2,max]){v.fillText(a.toFixed(2),0,Y(a)+5);line(v,[[56,Y(a)],[680,Y(a)]],'#dae1e7')}
 for(let k of [7,6,5])line(v,r.map((p,j)=>[X(j),Y(p[k])]),[teal,orange,gray][k-5],2);
 line(v,[[X(i),10],[X(i),218]],'#163751');
 $('stamp').textContent=((i+1)*.03).toFixed(2)+' s　·　第 '+(i+1)+' / '+r.length+' 拍';
 $('feet').innerHTML=['FL','FR','RL','RR'].map((f,j)=>'<span style="color:'+(t[8+j]>5?teal:'#acb9c7')+'">'+f+' '+Math.round(t[8+j])+' N</span>').join('　');
 $('info').innerHTML='<b>'+(g?(s.success?'到达并停稳':'未通过')+'　终点误差 '+(s.error*100).toFixed(1)+' cm':s.stop==='physical'?'触发物理停止':s.settled?'停稳通过':'连续步态')+'</b><br>单拍水平位移 RMSE '+(s.delta_rmse*1000).toFixed(2)+' mm<br>水平速度 RMSE '+s.velocity_rmse.toFixed(3)+' m/s'
}
pick.onchange=()=>{time.max=data[pick.value].r.length-1;time.value=time.max;draw()};time.oninput=draw;pick.onchange();
</script></html>"""


def main(folder):
    data = {}
    for key, s in json.loads((folder/"a2_results.json").read_text()).items():
        if not s["ticks"]:
            continue
        label = "PhysX" if key.startswith("phys") else "MuJoCo"
        rows = json.loads((folder/(key+".json")).read_text())["rows"]
        trace = []
        x = y = 0.
        for r in rows:
            x += r["dx"][0]
            y += r["dx"][1]
            values = [*r["xyz"][:2], x, y, r["yaw"]]
            values.extend((r[f][0]**2+r[f][1]**2)**.5 for f in ("v","pv","cmd"))
            trace.append([round(z,5) for z in values+ r["normal"]])
        label += " · "+key.replace("turn", "直移 ").replace("yaw", "转向 ").replace("unseen","新目标")
        data[label] = dict(s=s, r=trace)
    items = sorted(data.items(), key=lambda pair: ("edge-135" not in pair[0], pair[0]))
    (folder/"review.html").write_text(HTML.replace("DATA", json.dumps(dict(items), ensure_ascii=False)),
                                       encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
