import cv2,hashlib,csv,numpy as np
from pathlib import Path
catalog={r['clip']:r for r in csv.DictReader(open("FallFlow-Multiview/inputs/videos.csv"))}
rows=[]
for k,fr in [('C1',[32,50,85]),('H38',[80,110,152]),('H39',[93,135,165]),('C63',[465,512,548]),('H20',[82,117,170])]:
 f=Path('originals/le-'+k+'.avi')
 assert hashlib.file_digest(f.open("rb"),"sha256").hexdigest()==catalog['le-'+k]['sha256']
 cap=cv2.VideoCapture(str(f))
 row=[]
 for i in range(max(fr)+1):
  ok,im=cap.read()
  if i in fr:row.append(cv2.resize(im,(280,210)))
 rows.append(np.hstack(row))
 cap.release()
cv2.imwrite('examples.jpg',np.vstack(rows))
