import cv2,hashlib
for k,begin in [('C1',.8),('H38',2.5),('C63',18.4)]:
 c=cv2.VideoCapture('originals/le-'+k+'.avi');i=round(c.get(5)*begin)
 for j in range(i+1):ok,im=c.read()
 c.set(1,i)
 ok,b=c.read();print(k,i,(im==b).mean(),flush=True)
 c.release()
