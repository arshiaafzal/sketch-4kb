"""clean demo-style beginnings"""
import sys,os,json,math,subprocess
from lib import *; from evaluate import NODE
st=-math.pi/2
def circ(cx,cy,r,a0,a1,n=16,ry=None): return [[cx+r*math.cos(a0+(a1-a0)*i/n),cy+(ry or r)*math.sin(a0+(a1-a0)*i/n)] for i in range(n+1)]
H=circ(128,128,100,st,st-6.2); T=[[H],[circ(128,128,100,st,st+6.2)],[circ(128,128,100,st,st-3.4)],[circ(128,128,100,st+.6,st+.6-6.2,ry=80)],[H,[[60,60],[50,-10],[100,34]]],[H,[[60,60],[50,-10],[100,34]],[[156,34],[206,-10],[196,60]]],[H,circ(95,105,9,st,st-6.2)],[H,[[95,100],[95,112]],[[160,100],[160,112]]],[circ(50,200,45,st,st-6.2)],[circ(50,200,45,st,st-6.2),circ(210,200,45,st,st-6.2)],[circ(50,200,45,st,st-6.2),circ(210,200,45,st,st-6.2),[[50,200],[100,130],[180,130],[210,200]]],[[[60,60],[50,-10],[100,34]],[[156,34],[206,-10],[196,60]]]]
rows=[];lab=[]
for f in sys.argv[2:]:
    json.dump([dict(s=t,d=0) for t in T],open('/tmp/cl.json','w')); subprocess.check_call([NODE,'run.js',f,'/tmp/cl.json','/tmp/clo.json'],env=dict(os.environ,**({'AR':'1'} if os.path.getsize(f)>300 else {}))); R=json.load(open('/tmp/clo.json'))['R']; rows.append([(t,R[str(i)]) for i,t in enumerate(T)]); lab.append(os.path.basename(f)[:22])
gallery(rows,sys.argv[1],labels=lab,cell=105)
