import urllib.request,sys,zipfile,shutil,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
def get(k):
 n=int(k[1:])
 group=('Coffee_room' if k[0]=='C' else 'Home')+('_01' if n<=(48 if k[0]=='C' else 30) else '_02')
 u='https://www.kaggle.com/api/v1/datasets/download/tuyenldvn/falldataset-imvia/'+quote(f'{group}/{group}/Videos/video ({n}).avi',safe='')
 out=Path('originals/le-'+k+'.avi')
 if out.exists():return
 for i in range(2):
  try:
   with urllib.request.urlopen(u,timeout=90) as r:
    print(k,r.status,r.headers.get('Content-Type'),flush=True)
    with open('originals/'+k+'.zip','wb') as dest:
     shutil.copyfileobj(r,dest)
   with zipfile.ZipFile('originals/'+k+'.zip') as z,z.open(z.namelist()[0]) as f,out.open('wb') as dst:shutil.copyfileobj(f,dst)
   print(k,'ok',out.stat().st_size,flush=True)
   return
  except Exception as e:print(k,str(e)[:140],flush=True)
with ThreadPoolExecutor(5) as p:list(p.map(get,sys.argv[1:]))
