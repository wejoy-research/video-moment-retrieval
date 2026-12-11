import os,re,json,glob,numpy as np,torch
from PIL import Image
from transformers import CLIPModel,CLIPProcessor
R=os.environ.get('LVMR_ROOT', os.getcwd())
os.makedirs(f'{R}/feats',exist_ok=True)
def parse_vtt(p):
    t=open(p,encoding='utf-8',errors='ignore').read(); segs=[]
    for blk in t.split('\n\n'):
        m=re.search(r'(\d+):(\d+):(\d+)\.\d+ --> (\d+):(\d+):(\d+)\.\d+',blk)
        if not m: continue
        a=int(m[1])*3600+int(m[2])*60+int(m[3])
        txt=' '.join(l for l in blk.split('\n')[1:] if '-->' not in l); txt=re.sub(r'<[^>]+>','',txt).strip()
        if txt: segs.append((a,txt))
    out=[];prev=[]
    for a,t in segs:   # drop rolling-caption repeats
        w=t.split(); k=0
        for i in range(min(len(prev),len(w)),0,-1):
            if prev[-i:]==w[:i]: k=i;break
        if w[k:]: out.append((a,' '.join(w[k:])))
        prev=w
    return out
dev='cuda'
cm=CLIPModel.from_pretrained('openai/clip-vit-base-patch32').to(dev).half().eval(); cp=CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
import sys
vids=[l.split()[0] for l in open(f'{R}/data/ids.txt')]
sh=int(sys.argv[1]);vids=vids[sh::3]
for v in vids:
    o=f'{R}/feats/{v}.npz'
    if os.path.exists(o): continue
    fs=sorted(glob.glob(f'{R}/data/frames/{v}/*.jpg')); embs=[]
    with torch.no_grad():
        for i in range(0,len(fs),128):
            x=cp(images=[Image.open(f) for f in fs[i:i+128]],return_tensors='pt')['pixel_values'].to(dev).half()
            e=cm.visual_projection(cm.vision_model(pixel_values=x).pooler_output)
            embs.append(torch.nn.functional.normalize(e.float(),dim=-1).cpu().numpy().astype(np.float16))
    sp=f'{R}/data/subs/{v}.vtt'; segs=parse_vtt(sp) if os.path.exists(sp) else []
    np.savez(o,clip=np.concatenate(embs),T=len(fs),segs=np.array(json.dumps(segs)))
    print(v,len(fs),'frames',len(segs),'segs',flush=True)
print('FEATS_DONE')
