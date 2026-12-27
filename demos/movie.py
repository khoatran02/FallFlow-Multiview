import cv2,numpy as np,subprocess,sys,csv,pickle,bisect
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
from pathlib import Path
P=Path('.')
from fallflow.box_features import MODELS
from fallflow.learning import Alarm
cv2.setNumThreads(1)
G='#72f1c4';W='#eff5fb';BL='#0a1520';CARD='#142535';GRAY='#acc0cf';OR='#ff967c';Y='#ffcf76'
COLS=['#ffc95e','#56e8ff','#dcabff','#fafafa']
NAME={'fall':'Ngã','sit':'Ngồi','normal':'Bình thường','bend':'Cúi người','lie':'Nằm'}
PLAN=[('le-C1',.8,'Ngã','Coffee room 01'),('le-H38',2.5,'Ngồi xuống','Home 02'),('le-C63',18.4,'Cúi người','Coffee room 02')]
MD=[key.replace('_',' ').capitalize() for key in MODELS]
@lru_cache(None)
def font(size,style):
 paths=[
   '/usr/share/fonts/truetype/'+('dejavu/DejaVuSansMono-Bold.ttf' if style==2 else 'artifacts/inter/Inter_'+('700Bold' if style else '400Regular')+'.ttf'),
   '/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if style else '')+'.ttf',
   'arialbd.ttf' if style else 'arial.ttf',
   '/System/Library/Fonts/Supplemental/Arial.ttf']
 for path in paths:
  try:return ImageFont.truetype(path,size)
  except OSError:continue
 raise RuntimeError('Install DejaVu Sans or Arial.')
def label(draw,x,y,s,size,col=W,b=0,anchor='lm'):
 draw.text((x,y),s,fill=col,font=font(size,b),anchor=anchor)
def hexcolor(c):
 return tuple(bytes.fromhex(c[1:]))[::-1]
def fixed(j):
 k,start,title,room=PLAN[j]
 f=Image.new('RGB',(1600,900),BL);d=ImageDraw.Draw(f)
 label(d,32,34,'FALLFLOW    /    LE2I     •     CCTV GÓC XIÊN',17,G,1)
 label(d,30,78,title,41,W,1)
 label(d,992,39,room+'    /    '+k[3:],21,W,1,'rm')
 label(d,992,78,'RGB gốc    ·    Phát chậm 0,5×',19,GRAY,0,'rm')
 for n,s in enumerate(PLAN):
  x=1025+184*n
  label(d,x,48,'0'+str(n+1)+'   '+s[2],19,G if j==n else GRAY,1)
  d.rounded_rectangle((x,78,x+169,83),3,fill='#334a5b' if n>=j else G)
 d.rounded_rectangle((1024,112,1568,207),15,fill='#163a3a')
 label(d,1045,141,'NHÃN THẬT',16,G,1)
 label(d,1546,141,'THỜI GIAN GỐC',16,G,1,'rm')
 for n,name in enumerate(MD):
  y=223+n*141
  d.rounded_rectangle((1024,y,1568,y+130),14,fill=CARD)
  d.rounded_rectangle((1043,y+15,1074,y+46),7,fill='#294356')
  label(d,1059,y+31,str(n+1),21,W,2,'mm')
  label(d,1087,y+31,name,20,GRAY,1)
  label(d,1545,y+72,'',17,W)
  d.rounded_rectangle((1045,y+101,1546,y+110),4,fill='#335063')
 label(d,1026,804,'Vạch trắng ở 50%   ·   Báo khi đạt 2/3 mẫu',18,GRAY)
 label(d,1026,829,'Dự đoán ngoài mẫu   /   XGBoost',17,GRAY)
 d.line((32,848,1568,848),fill='#2c4254',width=1)
 label(d,32,873,'Optical Flow  ×3',18,W,1)
 for n,(s,x) in enumerate(zip(['Trên','Giữa','Dưới','Chưa gán'],[214,312,407,505])):
  d.ellipse((x,867,x+11,878),fill=COLS[n])
  label(d,x+19,873,s,17,GRAY)
 label(d,1568,873,'Le2i  ·  Charfi et al.      /      Nhãn OmniFall  ·  Schneider et al.  ·  CC BY-NC 4.0     +     rà soát thủ công',16,GRAY,0,'rm')
 return f

def arrows(im,box,pts,tid):
 im=cv2.resize(im,(960,720),interpolation=cv2.INTER_CUBIC)
 p,q,g=pts;rgb=hexcolor(G);dark=hexcolor(BL)
 choices=sorted(zip(p,q,g),key=lambda row:-np.linalg.norm(row[1]-row[0]))
 kept=[]
 for a,b,c in choices:
  v=b-a;norm=np.linalg.norm(v)
  if norm<.32:continue
  if any(np.dot(a-t,a-t)<22 for t in kept):continue
  kept.append(a)
  if len(kept)>26:break
  start=tuple(np.rint(a*3).astype(int));end=tuple(np.rint((a+3*v)*3).astype(int));color=hexcolor(COLS[c])
  tip=min(.48,7/max(1,9*norm))
  for co,ww in [(dark,4),(color,2)]:
   cv2.arrowedLine(im,start,end,co,ww,cv2.LINE_AA,tipLength=tip)
 if len(kept)<5:
  for pt,h in zip(q[::2],g[::2]):
   xy=tuple(np.int32(pt*3))
   cv2.circle(im,xy,3,dark,-1,cv2.LINE_AA);cv2.circle(im,xy,2,hexcolor(COLS[h]),-1,cv2.LINE_AA)
 x,y,r,b=np.int32(np.clip(np.rint(box*3),[2,2,2,2],[957,717,957,717]))
 for co,w in [(dark,5),(rgb,2)]:cv2.rectangle(im,(x,y),(r,b),co,w,cv2.LINE_AA)
 for xx,s in [(x,1),(r,-1)]:
  for yy,z in [(y,1),(b,-1)]:cv2.polylines(im,[np.array([(xx+s*16,yy),(xx,yy),(xx,yy+z*16)],np.int32)],False,rgb,4,cv2.LINE_AA)
 ix=min(x,878);iy=y-34 if y>=34 else y+4
 cv2.rectangle(im,(ix,iy),(ix+78,iy+31),rgb,-1)
 cv2.putText(im,'ID '+str(tid).zfill(2),(ix+7,iy+22),0,.67,dark,2,cv2.LINE_AA)
 return Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
def read(name):
 with open(P/name) as a:return list(csv.DictReader(a))
scores=read('runs/study/scores.csv')
segments=read('data/inputs/segments.csv')
events=read('runs/study/events.csv')
def data(k):
 rows=[r for r in scores if r['video']==k]
 out={}
 for c in MODELS:
  sub=sorted([r for r in rows if r['model']==c],key=lambda r:int(r['frame']))
  alarm=Alarm(.5);alarms=[]
  for r in sub:
   state,onset=alarm.step(float(r['time']),float(r['score']))
   r['state']=state
   if onset:alarms.append(float(r['time']))
   out.setdefault(int(r['frame']),[]).append(r)
  np.testing.assert_allclose(alarms,[float(r['at_s']) for r in events if r['video']==k and r['model']==c and r['result']!='FN'],atol=1e-5)
 return out

def gen(j,preview=False):
 k,begin,title,room=PLAN[j]
 base=fixed(j)
 meta=pickle.load(open(P/'runs'/(k+'.pk'),'rb'));o=data(k);ids=sorted(o)
 ann=[r for r in segments if r['video']==k]
 cap=cv2.VideoCapture('data/videos/'+k+'.avi');fps=cap.get(5)
 fromframe=round(begin*fps)
 cap.set(1,fromframe)
 now=-1
 for n in range(250):
  i=fromframe+int(n*fps/50+1e-5)
  if i!=now:
   ok,im=cap.read();assert ok
   now=i
   t,people=meta[i]
   h=bisect.bisect_right(ids,i)-1
   rows=o[ids[h]]
   assert len(rows)==4 and h>=0 and 0<=t-float(rows[0]['time'])+.000001<.165
   tid=int(rows[0]['track']); assert tid in people,(k,i,tid)
   if preview and n not in [0,65,120,180,230] and (n+1 not in [0,65,120,180,230]):continue
   f=base.copy()
   f.paste(arrows(im,*people[tid],tid),(32,112))
   d=ImageDraw.Draw(f)
   truth=next(r['label'] for r in ann if float(r['start'])<=t+1e-6<float(r['end']))
   label(d,1045,177,NAME[truth],28,W,1)
   label(d,1546,177,(f'{t:.2f} s').replace('.',','),26,W,2,'rm')
   for m,r in enumerate(rows):
    y=223+m*141
    p=float(r['score']);pred=r['prediction'];col=OR if p>=.5 else G
    if r['state']=='ALERT':
     d.rounded_rectangle((1433,y+13,1547,y+46),7,fill='#642f31')
     label(d,1490,y+30,'BÁO NGÃ',16,'#ffb197',1,'mm')
    label(d,1045,y+73,NAME[pred],27,OR if pred=='fall' else W,1)
    label(d,1546,y+73,'Điểm ngã  '+(f'{100*p:.1f}%').replace('.',','),21,col,1,'rm')
    if p>.003:d.rounded_rectangle((1045,y+101,1045+round(501*p),y+110),min(4,int(p*250)),fill=col)
    d.line((1296,y+96,1296,y+116),fill=W,width=2)
  if preview and n not in [0,65,120,180,230]:continue
  ff=f.copy();df=ImageDraw.Draw(ff)
  x=1025+184*j
  df.rounded_rectangle((x,78,x+max(3,round(169*(n+1)/250)),83),2,fill=G)
  yield n,ff
 cap.release()
if __name__=='__main__':
 if 'preview' in sys.argv:
  for j in range(3):
   for n,f in gen(j,True):f.resize((960,540)).save(f'runs/sample{j}-{n}.jpg',quality=93)
 else:
  p=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-s','1600x900','-pix_fmt','rgb24','-r','25','-i','-','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart','-metadata','title=FallFlow | Le2i CCTV RGB | Four feature sets','-metadata','comment=Le2i, Charfi et al. (2013). Labels adapted from OmniFall, Schneider et al., CC BY-NC 4.0. Research demo, half speed.','runs/FallFlow-CCTV-Le2i-RGB.mp4'],stdin=subprocess.PIPE)
  try:
   for j in range(3):
    for n,f in gen(j):p.stdin.write(f.tobytes())
    print('done',j,n+1,flush=True)
  finally:p.stdin.close();assert p.wait()==0
