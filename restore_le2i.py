"""Run from the extracted project with Python 3.11+ and FFmpeg on PATH.
Reconstruct and verify the exact AVI byte streams used by the FallFlow experiment."""
import csv
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

def restore(item, folder, dest):
    filename=item['clip']
    target=dest/(filename+'.avi')
    if target.exists():
        with target.open('rb') as file:
            if hashlib.file_digest(file,'sha256').hexdigest()!=item['sha256']:
                raise FileExistsError(f'Existing video differs: {target}. Move it aside before restoring.')
        print('Verified',filename,flush=True)
        return
    source=folder/(filename+'.mkv')
    meta=json.loads((folder/(filename+'.json')).read_text())
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        tmp=Path(tmp)
        raw=tmp/'frames.bgr'
        subprocess.run(['ffmpeg','-v','error','-nostdin','-i',str(source),'-map','0:v:0','-fps_mode','passthrough','-c:v','rawvideo','-pix_fmt','bgr24','-threads','1','-f','rawvideo',str(raw)],check=True)
        avi=tmp/'restore.avi'
        assert raw.stat().st_size==230400*int(item['frames'])
        with (folder/(filename+'.aux')).open('rb') as side,raw.open('rb') as pixels,avi.open('wb') as output:
            for gap in meta:
                output.write(side.read(gap))
                frame=pixels.read(230400)
                output.write(b''.join(frame[i:i+960] for i in range(229440,-1,-960)))
            output.write(side.read())
        with avi.open('rb') as file:
            if hashlib.file_digest(file,'sha256').hexdigest()!=item['sha256']:
                raise ValueError(f'Checksum mismatch: {filename}')
        avi.rename(target)
        print('Verified',filename,flush=True)

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    dest=root/'data'
    dest.mkdir(exist_ok=True)
    with (root/'inputs/videos.csv').open(encoding='utf-8') as file:
        for item in csv.DictReader(file):
            if item['view']=='oblique':
                restore(item,root/'le2i_lossless',dest)
    print('32 Le2i AVI files verified.')
