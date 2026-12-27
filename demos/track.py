import csv,json,pickle,hashlib
from pathlib import Path
import numpy as np,cv2
P=Path('.')
from fallflow.pipeline import frames
cv2.setNumThreads(1)
meta={r['clip']:r for r in csv.DictReader(open(P/'data/inputs/videos.csv'))}
scores={k:{} for k in ('le-C1','le-H38','le-C63')}
for r in csv.DictReader(open(P/'runs/study/scores.csv')):
 if r['model']=='rotation_invariant' and r['video'] in scores:scores[r['video']][int(r['frame'])]=r
import gzip
d={ (r['video'],int(r['frame'])):r for r in csv.DictReader(gzip.open(P/'data/inputs/windows.csv.gz','rt')) if r['video'] in scores}
cols=json.load(open(P/'runs/study/rotation_invariant/meta.json'))['features']
for k,s in scores.items():
 video=Path('data/videos')/(k+'.avi')
 assert hashlib.file_digest(video.open('rb'),'sha256').hexdigest()==meta[k]['sha256']
 boxes=json.load(open(P/'data/detections'/(k+'.json')))
 count=0;out=[]
 for i,t,fps,im,people,updates in frames(video,None,3,boxes,True,coffee=k.startswith('le-C')):
  if i in s:
   tid=int(s[i]['track'])
   assert tid in updates,(k,i,tid)
   v=updates[tid];w=d[k,i]
   np.testing.assert_allclose([v[c] for c in cols],[float(w[c]) if w[c] else np.nan for c in cols],rtol=1e-5,atol=1e-5)
   count+=1
  out.append([t,{tid:(p.box.copy(),tuple(a.copy() for a in p.arrows))for tid,p in people.items()}])
 assert len(s)==count
 print(k,len(out),count,len(cols),'all match',flush=True)
 pickle.dump(out,open(P/'runs'/(k+'.pk'),'wb'))
