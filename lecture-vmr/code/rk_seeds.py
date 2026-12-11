"""Ranker seeds (camera-ready): run_exp.py unchanged except that LightGBM gets an explicit seed
and runs deterministically, and only the learned-ranker outputs are written (out/rk_seed{S}.json).
Usage: python rk_seeds.py <seed>"""
import json,os,sys,glob,collections,numpy as np,torch,random
SEED=int(sys.argv[1])
from sentence_transformers import SentenceTransformer
from transformers import CLIPModel,CLIPProcessor
from rank_bm25 import BM25Okapi
import lightgbm as lgb
R=os.environ.get('LVMR_ROOT', os.getcwd()); OUT=f'{R}/out'; os.makedirs(OUT,exist_ok=True)
STRIDE,WL=10,30; TAU=15.0; LCAP=120
Q=json.load(open(f'{R}/data/queries_clean.json'))
have={os.path.basename(p)[:-4] for p in glob.glob(f'{R}/feats/*.npz')} & {os.path.basename(p)[:-4] for p in glob.glob(f'{R}/mad/*.npy')}
Q=[q for q in Q if q['video_id'] in have]; vids=sorted({q['video_id'] for q in Q})
print(len(Q),'queries',len(vids),'videos',flush=True)
dev='cuda'; st=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device=dev)
cm=CLIPModel.from_pretrained('openai/clip-vit-base-patch32').to(dev).eval(); cp=CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
def clip_text(q):
    with torch.no_grad():
        x=cp(text=[q],return_tensors='pt',padding=True,truncation=True).to(dev)
        e=cm.text_projection(cm.text_model(**x).pooler_output); return torch.nn.functional.normalize(e,dim=-1)[0].cpu().numpy()
def iou(p,g):
    i=max(0,min(p[1],g[1])-max(p[0],g[0])); u=max(p[1],g[1])-min(p[0],g[0]); return i/u if u>0 else 0.0
def toks(s): return [w for w in ''.join(c.lower() if c.isalnum() else ' ' for c in s).split() if len(w)>1]
CTX={}
for v in vids:
    z=np.load(f'{R}/feats/{v}.npz'); T=int(z['T']); C=z['clip'].astype(np.float32); segs=json.loads(str(z['segs']))
    wins=[(a,min(a+WL,T)) for a in range(0,max(T-15,1),STRIDE) if min(a+WL,T)-a>=15]
    wt=[' '.join(t for s,t in segs if a<=s<b) or ' ' for a,b in wins]
    we=st.encode(wt,normalize_embeddings=True,batch_size=128)
    bm=BM25Okapi([toks(t) or ['_'] for t in wt])
    CTX[v]=dict(T=T,C=C,wins=wins,we=we,bm=bm,wt=wt,mad=np.load(f'{R}/mad/{v}.npy'))
QE={}; QC={}
for q in Q: QE[q['video_id'],q['query_id']]=st.encode([q['query']],normalize_embeddings=True)[0]; QC[q['video_id'],q['query_id']]=clip_text(q['query'])
def zs(x): return (x-x.mean())/(x.std()+1e-6)
def feats(q):
    c=CTX[q['video_id']]; k=(q['video_id'],q['query_id']); wins=c['wins']; nW=len(wins)
    ts=c['we']@QE[k]; bm=c['bm'].get_scores(toks(q['query'])); sims=c['C']@QC[k]; szs=zs(sims)
    cmax=np.array([szs[a:b].max() for a,b in wins]); cmean=np.array([szs[a:b].mean() for a,b in wins])
    tz=zs(ts); bz=zs(np.asarray(bm,dtype=np.float32)); tr=np.argsort(np.argsort(-ts))/nW; cr=np.argsort(np.argsort(-cmax))/nW
    pr=np.r_[tz[:1],tz[:-1]]; nx=np.r_[tz[1:],tz[-1:]]
    pos=np.array([(a+b)/2/c['T'] for a,b in wins]); nw=np.array([len(t.split()) for t in c['wt']],dtype=np.float32)
    X=np.stack([ts,tz,bz,tr,cmax,cmean,cr,pr,nx,pos,nw],1)
    return X,ts,sims
F={}
for q in Q: F[q['video_id'],q['query_id']]=feats(q)
def rel(q,wins):
    g=(q['start'],q['end']); out=[]
    for a,b in wins:
        ov=max(0,min(b,g[1])-max(a,g[0])); out.append(int(round(4*ov/max(b-a,1))))
    return np.array(out)
def snap(c,s,e):
    B=np.where(c['mad']>TAU)[0]; T=c['T']
    if len(B)==0: return s,e
    ss=max([0]+[b for b in B if b<=s]); ee=min([T]+[b for b in B if b>=e])
    return (ss,ee) if ee-ss<=LCAP else (s,e)
def expand(c,curve,i,alpha):
    v=(curve-curve.min())/(curve.max()-curve.min()+1e-9); j0=j1=i
    while j0>0 and v[j0-1]>=alpha: j0-=1
    while j1<len(v)-1 and v[j1+1]>=alpha: j1+=1
    s,e=c['wins'][j0][0],c['wins'][j1][1]
    if e-s>LCAP: m=(c['wins'][i][0]+c['wins'][i][1])/2; s,e=max(0,m-LCAP/2),min(c['T'],m+LCAP/2)
    return s,e
def clipwin(c,t): return (max(0,t-15),min(c['T'],t+15))
def predict(q,method,model=None,alpha=0.8):
    c=CTX[q['video_id']]; X,ts,sims=F[q['video_id'],q['query_id']]; wins=c['wins']; T=c['T']
    if method=='random': a=random.randrange(0,max(1,T-30)); return (a,a+30)
    if method=='B1': return clipwin(c,int(sims.argmax()))
    if method=='B2':
        best=max(range(0,T-14,30),key=lambda a: float((c['C'][a:a+30].mean(0)/ (np.linalg.norm(c['C'][a:a+30].mean(0))+1e-9))@QC[q['video_id'],q['query_id']])); return (best,min(T,best+30))
    ng=[i for i,(a,b) in enumerate(wins) if a%30==0]
    if method=='B3': i=max(ng,key=lambda i:ts[i]); return wins[i]
    if method=='zs_full':
        top=sorted(ng,key=lambda i:-ts[i])[:3]; best=None
        for i in top:
            a,b=wins[i]; t=a+int(sims[a:b].argmax()); sc=sims[t]
            if best is None or sc>best[0]: best=(sc,t)
        s,e=clipwin(c,best[1]); return snap(c,s,e)
    sc=model.predict(X); i=int(sc.argmax())
    if method=='rk': return wins[i]
    if method=='rk_exp': return expand(c,sc,i,alpha)
    if method=='rk_exp_snap': return snap(c,*expand(c,sc,i,alpha))
def recall3(q,model=None):
    c=CTX[q['video_id']]; X,ts,_=F[q['video_id'],q['query_id']]; g=(q['start'],q['end']); wins=c['wins']
    sc=ts if model is None else model.predict(X)
    ng=[i for i,(a,b) in enumerate(wins) if (model is not None) or a%30==0]
    top=sorted(ng,key=lambda i:-sc[i])[:3]; return float(any(iou(wins[i],g)>0 for i in top))
def metrics(rows):
    I=np.array([r[0] for r in rows]); return dict(R1_03=float((I>=.3).mean()),R1_05=float((I>=.5).mean()),R1_07=float((I>=.7).mean()),mIoU=float(I.mean()),n=len(I))
def fit(train_q):
    Xs=[];ys=[];gs=[]
    for q in train_q:
        X,_,_=F[q['video_id'],q['query_id']]; Xs.append(X); ys.append(rel(q,CTX[q['video_id']]['wins'])); gs.append(len(X))
    m=lgb.LGBMRanker(objective='lambdarank',n_estimators=200,learning_rate=0.05,num_leaves=15,min_child_samples=20,subsample=0.8,colsample_bytree=0.8,verbose=-1,label_gain=[0,1,3,7,15],random_state=SEED,deterministic=True,force_row_wise=True,n_jobs=8)
    m.fit(np.concatenate(Xs),np.concatenate(ys),group=gs); return m
METH=['rk','rk_exp','rk_exp_snap']
res=collections.defaultdict(list); per_q=[]; rc3=collections.defaultdict(list); alphas=[]
random.seed(SEED); np.random.seed(SEED)
K=5
for k in range(K):
    te=set(vids[k::K]); va=set(vids[(k+1)%K::K]); tr=[v for v in vids if v not in te and v not in va]
    trq=[q for q in Q if q['video_id'] in tr]; vaq=[q for q in Q if q['video_id'] in va]; teq=[q for q in Q if q['video_id'] in te]
    m=fit(trq)
    bestA=max([.5,.6,.7,.8,.9],key=lambda a:np.mean([iou(predict(q,'rk_exp_snap',m,a),(q['start'],q['end'])) for q in vaq])); alphas.append(bestA)
    for q in teq:
        g=(q['start'],q['end'])
        for me in METH:
            reps=20 if me=='random' else 1
            for _ in range(reps):
                p=predict(q,me,m,bestA); res[me].append((iou(p,g),q['type'],k)); 
            if me!='random': per_q.append(dict(video=q['video_id'],qid=q['query_id'],type=q['type'],method=me,pred=[float(p[0]),float(p[1])],gt=g,iou=iou(p,g),fold=k))
        rc3['text_top3'].append(recall3(q)); rc3['ranker_top3'].append(recall3(q,m))
    print('fold',k,'done; alpha',bestA,flush=True)
tab={me:metrics(res[me]) for me in METH}
bytype={me:{t:metrics([r for r in res[me] if r[1]==t]) for t in ['conceptual','definitional','procedural']} for me in METH}
foldstd={me:{m_:float(np.std([metrics([r for r in res[me] if r[2]==k])[m_] for k in range(K)])) for m_ in ['R1_05','mIoU']} for me in METH}
gtd=[q['end']-q['start'] for q in Q]
out=dict(n_queries=len(Q),n_videos=len(vids),table=tab,by_type=bytype,fold_std=foldstd,cand_recall3={k:float(np.mean(v)) for k,v in rc3.items()},alphas=alphas,gt_dur=dict(mean=float(np.mean(gtd)),median=float(np.median(gtd))))
out['seed']=SEED; out['per_query']=per_q
json.dump(out,open(f'{OUT}/rk_seed{SEED}.json','w'))
print(json.dumps(tab),flush=True)
print('EXP_DONE')
