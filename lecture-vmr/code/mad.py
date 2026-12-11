import os,glob,numpy as np
from PIL import Image
from multiprocessing import Pool
R=os.environ.get('LVMR_ROOT', os.getcwd()); os.makedirs(f'{R}/mad',exist_ok=True)
def g(p): return np.asarray(Image.open(p).convert('L'),dtype=np.float32)
def do(v):
    o=f'{R}/mad/{v}.npy'
    if os.path.exists(o): return v
    fs=sorted(glob.glob(f'{R}/data/frames/{v}/*.jpg')); D=[0.0]; prev=g(fs[0])
    for f in fs[1:]:
        cur=g(f); D.append(float(np.abs(cur-prev).mean()) if cur.shape==prev.shape else 0.0); prev=cur
    np.save(o,np.array(D,dtype=np.float32)); return v
if __name__=='__main__':
    vids=[l.split()[0] for l in open(f'{R}/data/ids.txt')]
    with Pool(12) as p:
        for v in p.imap_unordered(do,vids): print(v,flush=True)
    print('MAD_DONE')
