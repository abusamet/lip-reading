# SPDX-License-Identifier: MIT
# Author: Abu Samet Ibna Haque
"""Landmark-based lip-reading prototype: features, visemes, DTW templates."""
from __future__ import annotations
import csv, io, json, math, random
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict

# MediaPipe Face Mesh lip contour indices (outer+inner, commonly published set)
MEDIAPIPE_LIPS=[61,146,91,181,84,17,314,405,321,375,291,308,324,318,402,317,14,87,178,88,95,185,40,39,37,0,267,269,270,409,415,310,311,312,13,82,81,80,191,78]
# dlib 68-point mouth = 48..67
DLIB_MOUTH=list(range(48,68))

def _pt(p):
    if isinstance(p,dict): return (float(p.get("x",0)),float(p.get("y",0)))
    return (float(p[0]),float(p[1]))

def mouth_points(frame):
    pts=[_pt(p) for p in frame]
    if len(pts)>=468: return [pts[i] for i in MEDIAPIPE_LIPS]
    if len(pts)==68: return [pts[i] for i in DLIB_MOUTH]
    if len(pts)>=8: return pts  # already mouth-only
    raise ValueError("frame needs >=8 mouth points, 68, or 468 landmarks")

def _dist(a,b): return math.hypot(a[0]-b[0],a[1]-b[1])
def _area(pts):
    s=0.0
    for i in range(len(pts)):
        x1,y1=pts[i]; x2,y2=pts[(i+1)%len(pts)]; s+=x1*y2-x2*y1
    return abs(s)/2

@dataclass
class MouthFeatures:
    width:float; height:float; aspect:float; openness:float; roundness:float
    area_norm:float; corner_lift:float; centroid_x:float; centroid_y:float
    def vector(self): return [self.aspect,self.openness,self.roundness,self.area_norm,self.corner_lift]

def extract_features(frame)->MouthFeatures:
    pts=mouth_points(frame)
    xs=[p[0] for p in pts]; ys=[p[1] for p in pts]
    w=max(xs)-min(xs); h=max(ys)-min(ys)
    if w<=0: raise ValueError("degenerate mouth width")
    cx=sum(xs)/len(xs); cy=sum(ys)/len(ys)
    # corners: leftmost/rightmost points; lift = corner y relative to centroid (image y down -> negative = raised)
    left=min(pts,key=lambda p:p[0]); right=max(pts,key=lambda p:p[0])
    corner_lift=((cy-left[1])+(cy-right[1]))/(2*w)
    aspect=h/w
    openness=min(1.0,aspect*2.2)
    roundness=max(0.0,1.0-abs(aspect-0.62)/0.62) if aspect>0.18 else aspect/0.18*0.4
    return MouthFeatures(round(w,6),round(h,6),round(aspect,6),round(openness,6),
        round(roundness,6),round(_area(pts)/(w*w),6),round(corner_lift,6),round(cx,6),round(cy,6))

def sequence_features(frames):
    feats=[extract_features(f) for f in frames]
    out=[]
    prev=None
    for f in feats:
        v=f.vector()
        delta=[0.0]*len(v) if prev is None else [round(a-b,6) for a,b in zip(v,prev)]
        out.append(v+delta); prev=v
    return out

def load_landmarks(text, fmt=None):
    """JSON: [[ [x,y],...],...] or {"frames":[...]} ; CSV: frame,x,y rows."""
    t=text.strip()
    if fmt=="csv" or (fmt is None and t and not t.startswith(("[","{"))):
        rows=list(csv.DictReader(io.StringIO(t)))
        frames=defaultdict(list)
        for r in rows: frames[int(r.get("frame",0))].append((float(r["x"]),float(r["y"])))
        return [frames[k] for k in sorted(frames)]
    data=json.loads(t)
    if isinstance(data,dict): data=data.get("frames") or data.get("landmarks") or []
    # single frame?
    if data and isinstance(data[0],(list,tuple)) and data[0] and isinstance(data[0][0],(int,float)):
        return [data]
    return data

# --- Visemes ---
VISEMES={
 "REST":"mouth closed/neutral","BILABIAL":"p b m — lips closed","LABIODENTAL":"f v — teeth on lower lip",
 "DENTAL":"th — tongue at teeth","ALVEOLAR":"t d n l — tongue ridge","SIBILANT":"s z — teeth near-closed",
 "VELAR":"k g ng — back open","OPEN_VOWEL":"a — jaw open","MID_VOWEL":"e — mid open spread",
 "ROUNDED":"o u w — lips rounded","SPREAD":"i — wide spread","RHOTIC":"r — slight rounding"}
EN_PHONEME_VISEME={**{p:"BILABIAL" for p in "pbm"},**{p:"LABIODENTAL" for p in "fv"},
 **{p:"ALVEOLAR" for p in "tdnl"},**{p:"SIBILANT" for p in "sz"},**{p:"VELAR" for p in ["k","g","ng"]},
 "a":"OPEN_VOWEL","e":"MID_VOWEL","i":"SPREAD","o":"ROUNDED","u":"ROUNDED","w":"ROUNDED","r":"RHOTIC","th":"DENTAL"}
BN_VISEME={"প":"BILABIAL","ফ":"BILABIAL","ব":"BILABIAL","ভ":"BILABIAL","ম":"BILABIAL",
 "ত":"DENTAL","থ":"DENTAL","দ":"DENTAL","ধ":"DENTAL","ন":"ALVEOLAR","ট":"ALVEOLAR","ঠ":"ALVEOLAR","ড":"ALVEOLAR","ঢ":"ALVEOLAR","ণ":"ALVEOLAR","ল":"ALVEOLAR",
 "ক":"VELAR","খ":"VELAR","গ":"VELAR","ঘ":"VELAR","ঙ":"VELAR","চ":"SIBILANT","ছ":"SIBILANT","জ":"SIBILANT","ঝ":"SIBILANT","শ":"SIBILANT","ষ":"SIBILANT","স":"SIBILANT","হ":"VELAR",
 "অ":"OPEN_VOWEL","আ":"OPEN_VOWEL","এ":"MID_VOWEL","ঐ":"MID_VOWEL","ই":"SPREAD","ঈ":"SPREAD","ও":"ROUNDED","ঔ":"ROUNDED","উ":"ROUNDED","ঊ":"ROUNDED","র":"RHOTIC","ড়":"RHOTIC","ঢ়":"RHOTIC","য়":"SPREAD"}
BN_VOWEL_SIGN={"া":"OPEN_VOWEL","ি":"SPREAD","ী":"SPREAD","ু":"ROUNDED","ূ":"ROUNDED","ে":"MID_VOWEL","ৈ":"MID_VOWEL","ো":"ROUNDED","ৌ":"ROUNDED","ৃ":"RHOTIC"}

def text_to_visemes(text, lang="en"):
    out=[]
    if lang=="bn":
        for ch in text:
            if ch in BN_VISEME: out.append(BN_VISEME[ch])
            elif ch in BN_VOWEL_SIGN: out.append(BN_VOWEL_SIGN[ch])
            elif ch.isspace(): out.append("REST")
        return out
    t=text.lower(); i=0
    while i<len(t):
        if t[i:i+2] in ("th","ng"): out.append(EN_PHONEME_VISEME[t[i:i+2]]); i+=2; continue
        ch=t[i]
        if ch in EN_PHONEME_VISEME: out.append(EN_PHONEME_VISEME[ch])
        elif ch.isspace(): out.append("REST")
        elif ch=="y": out.append("SPREAD")
        elif ch in "cj": out.append("SIBILANT")
        elif ch=="h": out.append("VELAR")
        elif ch=="q": out.append("VELAR")
        elif ch=="x": out.append("VELAR")
        i+=1
    return out

def classify_viseme(f:MouthFeatures)->str:
    if f.aspect<0.07: return "BILABIAL"
    if f.aspect<0.14 and f.corner_lift>0.03: return "SPREAD"
    if f.aspect<0.16: return "SIBILANT"
    if f.aspect>0.52: return "OPEN_VOWEL"
    if f.roundness>0.72 and f.aspect>0.34: return "ROUNDED"
    if f.aspect>0.30: return "MID_VOWEL"
    if f.corner_lift>0.05: return "SPREAD"
    return "ALVEOLAR"

def viseme_sequence(frames, smooth=1):
    seq=[classify_viseme(extract_features(f)) for f in frames]
    if smooth>1:
        seq=[Counter(seq[max(0,i-smooth//2):i+smooth//2+1]).most_common(1)[0][0] for i in range(len(seq))]
    # collapse repeats
    out=[]
    for v in seq:
        if not out or out[-1]!=v: out.append(v)
    return out

# --- DTW template phrase recognition ---
def _euclid(a,b): return math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))
def dtw(a,b,band=None):
    if not a or not b: return float("inf")
    n,m=len(a),len(b); INF=float("inf")
    prev=[INF]*(m+1); prev[0]=0.0
    for i in range(1,n+1):
        cur=[INF]*(m+1)
        lo=1 if band is None else max(1,i-band); hi=m if band is None else min(m,i+band)
        for j in range(lo,hi+1):
            cost=_euclid(a[i-1],b[j-1])
            cur[j]=cost+min(prev[j],cur[j-1],prev[j-1])
        prev=cur
    return prev[m]/max(n,m)

class PhraseRecognizer:
    def __init__(self, unknown_threshold=0.55, margin=0.04):
        self.templates={}; self.unknown_threshold=unknown_threshold; self.margin=margin
    def train(self,label,frames): self.templates.setdefault(label,[]).append(sequence_features(frames)); return self
    def train_many(self,samples):
        for label,frames in samples: self.train(label,frames)
        return self
    def predict(self,frames):
        if not self.templates: raise ValueError("no templates trained")
        q=sequence_features(frames); scores={}
        for label,tmpls in self.templates.items():
            scores[label]=min(dtw(q,t) for t in tmpls)
        ranked=sorted(scores.items(),key=lambda kv:kv[1])
        best,dist=ranked[0]; second=ranked[1][1] if len(ranked)>1 else dist+1
        conf=round(1/(1+dist*4),4)
        unknown=dist>self.unknown_threshold or (second-dist)<self.margin and dist>0.18
        return {"label":None if unknown else best,"candidate":best,"unknown":unknown,
                "confidence":conf,"distance":round(dist,6),"margin":round(second-dist,6),
                "ranked":[{"label":k,"distance":round(v,6)} for k,v in ranked]}
    def to_json(self): return json.dumps({"threshold":self.unknown_threshold,"margin":self.margin,"templates":self.templates})
    @classmethod
    def from_json(cls,text):
        d=json.loads(text); r=cls(d.get("threshold",0.55),d.get("margin",0.04)); r.templates=d["templates"]; return r

def synthetic_frames(pattern,frames=24,width=0.30,cx=0.5,cy=0.62,noise=0.0,seed=1):
    """Generate mouth-only landmark frames; pattern = list of aspect ratios keyframes."""
    rnd=random.Random(seed); out=[]
    for i in range(frames):
        t=i/max(1,frames-1)*(len(pattern)-1); lo=int(t); hi=min(len(pattern)-1,lo+1)
        aspect=pattern[lo]+(pattern[hi]-pattern[lo])*(t-lo)
        h=width*aspect; pts=[]
        for k in range(20):
            ang=2*math.pi*k/20
            x=cx+math.cos(ang)*width/2; y=cy+math.sin(ang)*h/2
            if noise: x+=rnd.uniform(-noise,noise); y+=rnd.uniform(-noise,noise)
            pts.append([round(x,6),round(y,6)])
        out.append(pts)
    return out

DEMO_PHRASES={"hello":[0.08,0.45,0.18,0.55,0.30],"thank_you":[0.15,0.50,0.08,0.42,0.10],
 "yes":[0.12,0.38,0.12],"no":[0.45,0.10],"dhonnobad":[0.18,0.48,0.08,0.40,0.55,0.08],
 "bhalo_achi":[0.08,0.50,0.15,0.55,0.18,0.35]}

def demo_recognizer():
    r=PhraseRecognizer()
    for label,pat in DEMO_PHRASES.items():
        for s in range(3): r.train(label,synthetic_frames(pat,noise=0.0015*s,seed=s+1))
    return r

# --- PPM frame sequence proxy analyzer ---
def parse_ppm(data:bytes):
    tokens=[]; i=0
    while len(tokens)<4:
        while i<len(data) and chr(data[i]) in " \t\r\n": i+=1
        if data[i:i+1]==b"#":
            while i<len(data) and data[i] not in (10,13): i+=1
            continue
        j=i
        while j<len(data) and chr(data[j]) not in " \t\r\n": j+=1
        tokens.append(data[i:j].decode()); i=j
    magic,w,h,maxv=tokens[0],int(tokens[1]),int(tokens[2]),int(tokens[3])
    if magic not in ("P3","P6"): raise ValueError("only P3/P6 PPM")
    if magic=="P3":
        vals=list(map(int,data[i:].split())); pixels=[tuple(vals[k:k+3]) for k in range(0,w*h*3,3)]
    else:
        i+=1; raw=data[i:i+w*h*3]; pixels=[tuple(raw[k:k+3]) for k in range(0,len(raw),3)]
    return w,h,maxv,pixels

def ppm_mouth_proxy(data:bytes):
    """Estimate mouth openness from dark/red pixels in lower-centre ROI. Proxy only."""
    w,h,maxv,px=parse_ppm(data)
    x0,x1=int(w*0.32),int(w*0.68); y0,y1=int(h*0.52),int(h*0.88)
    dark=red=total=0
    for y in range(y0,y1):
        for x in range(x0,x1):
            r,g,b=px[y*w+x]; total+=1
            if (r+g+b)/3<0.35*maxv: dark+=1
            if r>1.25*g and r>1.25*b: red+=1
    return {"width":w,"height":h,"roi_dark_ratio":round(dark/max(1,total),4),
            "roi_red_ratio":round(red/max(1,total),4),
            "openness_proxy":round(min(1.0,dark/max(1,total)*3),4)}

def analyze_ppm_sequence(frames_bytes):
    stats=[ppm_mouth_proxy(b) for b in frames_bytes]
    vals=[s["openness_proxy"] for s in stats]
    return {"frames":len(stats),"stats":stats,"mean_openness":round(sum(vals)/len(vals),4) if vals else 0,
            "peak_openness":max(vals) if vals else 0,"note":"ROI darkness proxy, not landmark detection"}

# --- Dataset + metrics ---
def build_dataset(samples,seed=7,test_ratio=0.25):
    """samples: dicts with label, speaker, consent(bool), frames count. Consent required."""
    clean=[]; rejected=[]
    for s in samples:
        if not s.get("consent"): rejected.append({**s,"reason":"missing consent"}); continue
        if not s.get("label") or not s.get("speaker"): rejected.append({**s,"reason":"missing label/speaker"}); continue
        clean.append(s)
    rnd=random.Random(seed); idx=list(range(len(clean))); rnd.shuffle(idx)
    n_test=int(round(len(clean)*test_ratio))
    test=[clean[i] for i in idx[:n_test]]; train=[clean[i] for i in idx[n_test:]]
    return {"train":train,"test":test,"rejected":rejected,
            "stats":{"total":len(samples),"accepted":len(clean),"rejected":len(rejected),
                     "labels":dict(Counter(s["label"] for s in clean)),
                     "speakers":len({s["speaker"] for s in clean})}}

def confusion_matrix(y_true,y_pred):
    labels=sorted(set(y_true)|set(y_pred)); m={a:{b:0 for b in labels} for a in labels}
    for a,b in zip(y_true,y_pred): m[a][b]+=1
    return {"labels":labels,"matrix":m}

def classification_metrics(y_true,y_pred):
    if len(y_true)!=len(y_pred) or not y_true: raise ValueError("equal non-empty lists required")
    acc=sum(a==b for a,b in zip(y_true,y_pred))/len(y_true); per={}
    for lab in sorted(set(y_true)|set(y_pred)):
        tp=sum(a==b==lab for a,b in zip(y_true,y_pred))
        fp=sum(a!=lab and b==lab for a,b in zip(y_true,y_pred))
        fn=sum(a==lab and b!=lab for a,b in zip(y_true,y_pred))
        prec=tp/(tp+fp) if tp+fp else 0; rec=tp/(tp+fn) if tp+fn else 0
        per[lab]={"precision":round(prec,4),"recall":round(rec,4),
                  "f1":round(2*prec*rec/(prec+rec),4) if prec+rec else 0,"support":tp+fn}
    return {"accuracy":round(acc,4),"per_label":per,"confusion":confusion_matrix(y_true,y_pred)}

def _lev(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1): cur.append(min(prev[j]+1,cur[j-1]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]
def wer(ref,hyp):
    r,h=ref.split(),hyp.split(); return round(_lev(r,h)/len(r),4) if r else 0.0
def cer(ref,hyp): return round(_lev(list(ref),list(hyp))/len(ref),4) if ref else 0.0

PRIVACY_NOTES=["Use only with the speaker's informed consent.","Not for surveillance, identification, or covert recording.",
 "Landmarks/features stay local; no cloud upload in this toolkit.","Lip reading is ambiguous — never use alone for legal/medical decisions."]
