# SPDX-License-Identifier: MIT
# Author: Abu Samet Ibna Haque
"""Advanced features: diarization, emotion hints, silent commands, subtitles,
lip-sync score, augmentation, cross-validation, streaming, accessibility."""
from __future__ import annotations
import json, math, random
from collections import defaultdict
from .core import (PhraseRecognizer, classification_metrics, extract_features,
 sequence_features, synthetic_frames, text_to_visemes, viseme_sequence, wer)

# --- Multi-speaker diarization by face track id ---
def diarize(tracks):
    """tracks: {track_id: frames} or list of {track_id,start,end,frames}.
    Returns timeline segments with speaking activity (mouth motion energy)."""
    if isinstance(tracks,dict):
        tracks=[{"track_id":k,"start":0,"frames":v} for k,v in tracks.items()]
    segments=[]
    for t in tracks:
        feats=[extract_features(f) for f in t["frames"]]
        motion=[abs(feats[i].aspect-feats[i-1].aspect) for i in range(1,len(feats))]
        energy=round(sum(motion),4)
        segments.append({"track_id":t["track_id"],"start":t.get("start",0),
          "end":t.get("end",t.get("start",0)+len(feats)),"frames":len(feats),
          "motion_energy":energy,"speaking":energy>0.15,
          "mean_openness":round(sum(f.openness for f in feats)/len(feats),4) if feats else 0})
    segments.sort(key=lambda s:(s["start"],-s["motion_energy"]))
    active=[s for s in segments if s["speaking"]]
    return {"segments":segments,"speakers":len({s["track_id"] for s in segments}),
            "active_speakers":sorted({s["track_id"] for s in active}),
            "dominant":max(active,key=lambda s:s["motion_energy"])["track_id"] if active else None}

# --- Emotion-from-mouth hints (hint only, not diagnosis) ---
def emotion_hints(frames):
    feats=[extract_features(f) for f in frames]
    lift=sum(f.corner_lift for f in feats)/len(feats)
    open_mean=sum(f.openness for f in feats)/len(feats)
    spread=sum(1 for f in feats if f.aspect<0.16)/len(feats)
    scores={"happy_hint":round(max(0.0,lift*6+spread*0.3),3),
            "surprised_hint":round(max(0.0,open_mean-0.45),3),
            "tense_hint":round(max(0.0,spread*0.6-lift*2),3),
            "neutral_hint":round(max(0.0,0.5-abs(open_mean-0.35)),3)}
    top=max(scores,key=scores.get)
    return {"hints":scores,"top_hint":top,
            "note":"Mouth-shape hint only; not emotion recognition or diagnosis."}

# --- Silent speech command mode (Bangla commands) ---
BANGLA_COMMANDS={"shuru":"START","bondho":"STOP","ha":"YES","na":"NO","dhonnobad":"THANKS",
 "bhalo_achi":"I_AM_WELL","sahajjo":"HELP","pani":"WATER","khuda":"HUNGRY","basha":"HOME"}
COMMAND_PATTERNS={"shuru":[0.15,0.45,0.10,0.35],"bondho":[0.08,0.50,0.08,0.08],
 "ha":[0.12,0.38,0.12],"na":[0.45,0.10],"dhonnobad":[0.18,0.48,0.08,0.40,0.55,0.08],
 "bhalo_achi":[0.08,0.50,0.15,0.55,0.18,0.35],"sahajjo":[0.50,0.15,0.45,0.12],
 "pani":[0.08,0.45,0.15],"khuda":[0.35,0.55,0.20,0.45],"basha":[0.08,0.50,0.40,0.12]}
class SilentCommandMode:
    def __init__(self):
        self.recognizer=PhraseRecognizer(unknown_threshold=0.45)
        for label,pat in COMMAND_PATTERNS.items():
            for s in range(3): self.recognizer.train(label,synthetic_frames(pat,noise=0.0015*s,seed=s+2))
    def interpret(self,frames):
        r=self.recognizer.predict(frames)
        if r["unknown"]: return {**r,"command":None,"action":"ASK_REPEAT"}
        return {**r,"command":BANGLA_COMMANDS.get(r["label"],r["label"].upper()),"action":"EXECUTE_AFTER_CONFIRM"}

# --- Subtitle generator from viseme stream ---
def _ts(sec):
    ms=int(round(sec*1000)); h,ms=divmod(ms,3600000); m,ms=divmod(ms,60000); s,ms=divmod(ms,1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
def subtitles_from_visemes(segments,fps=25):
    """segments: [{start_frame,end_frame,text}] -> SRT string."""
    out=[]
    for i,seg in enumerate(segments,1):
        out.append(f"{i}\n{_ts(seg['start_frame']/fps)} --> {_ts(seg['end_frame']/fps)}\n{seg['text']}\n")
    return "\n".join(out)
def subtitles_from_frames(frames,recognizer,window=50,fps=25):
    segs=[]
    for start in range(0,len(frames),window):
        chunk=frames[start:start+window]
        if len(chunk)<5: continue
        r=recognizer.predict(chunk)
        text=r["label"] or "[unknown]"
        segs.append({"start_frame":start,"end_frame":start+len(chunk),"text":text.replace("_"," ")})
    return {"segments":segs,"srt":subtitles_from_visemes(segs,fps)}

# --- Lip-sync score vs audio transcript ---
def lip_sync_score(frames,transcript,lang="en"):
    observed=viseme_sequence(frames,smooth=3)
    expected=[v for v in text_to_visemes(transcript,lang) if v!="REST"]
    obs=[v for v in observed if v not in ("REST",)]
    # sequence similarity via edit distance
    from .core import _lev
    dist=_lev(expected,obs)
    score=round(max(0.0,1-dist/max(1,len(expected))),4)
    return {"score":score,"expected_visemes":expected,"observed_visemes":obs,
            "note":"Viseme-sequence similarity; not audio waveform sync measurement."}

# --- Augmentation ---
def augment_frames(frames,noise=0.002,speed=1.0,scale=1.0,seed=3):
    rnd=random.Random(seed); out=[]
    idx=[min(len(frames)-1,int(i*speed)) for i in range(max(1,int(len(frames)/speed)))] if speed!=1 else list(range(len(frames)))
    for i in idx:
        frame=[]
        for x,y in [(p[0],p[1]) if not isinstance(p,dict) else (p["x"],p["y"]) for p in frames[i]]:
            frame.append([round(0.5+(x-0.5)*scale+rnd.uniform(-noise,noise),6),
                          round(0.5+(y-0.5)*scale+rnd.uniform(-noise,noise),6)])
        out.append(frame)
    return out

# --- Cross-validation ---
def cross_validate(samples,k=3):
    """samples: [(label,frames)] stratified-ish round-robin folds."""
    if k<2: raise ValueError("k>=2")
    folds=[[] for _ in range(k)]
    by_label=defaultdict(list)
    for s in samples: by_label[s[0]].append(s)
    for label,items in by_label.items():
        for i,s in enumerate(items): folds[i%k].append(s)
    y_true=[]; y_pred=[]; fold_acc=[]
    for i in range(k):
        test=folds[i]; train=[s for j,f in enumerate(folds) if j!=i for s in f]
        r=PhraseRecognizer(unknown_threshold=10,margin=0).train_many(train)
        correct=0
        for label,frames in test:
            pred=r.predict(frames)["candidate"]; y_true.append(label); y_pred.append(pred)
            correct+=pred==label
        fold_acc.append(round(correct/len(test),4) if test else 0)
    return {"k":k,"fold_accuracy":fold_acc,
            "mean_accuracy":round(sum(fold_acc)/len(fold_acc),4),
            "metrics":classification_metrics(y_true,y_pred)}

# --- Model export / import JSON ---
def export_model(recognizer,meta=None):
    return json.dumps({"format":"lip-reading-templates/v1","meta":meta or {},
      "threshold":recognizer.unknown_threshold,"margin":recognizer.margin,
      "labels":sorted(recognizer.templates),"templates":recognizer.templates},ensure_ascii=False)
def import_model(text):
    d=json.loads(text)
    if d.get("format")!="lip-reading-templates/v1": raise ValueError("unknown model format")
    r=PhraseRecognizer(d.get("threshold",0.55),d.get("margin",0.04)); r.templates=d["templates"]; return r

# --- Real-time streaming API ---
class StreamingRecognizer:
    def __init__(self,recognizer,window=30,min_frames=10):
        self.recognizer=recognizer; self.window=window; self.min_frames=min_frames
        self.buffer=[]; self.count=0
    def push_frame(self,frame):
        self.buffer.append(frame); self.count+=1
        if len(self.buffer)>self.window: self.buffer=self.buffer[-self.window:]
        if len(self.buffer)<self.min_frames:
            return {"ready":False,"frames_seen":self.count,"buffered":len(self.buffer)}
        r=self.recognizer.predict(self.buffer)
        return {"ready":True,"frames_seen":self.count,**r}
    def reset(self): self.buffer=[]; self.count=0

# --- Accessibility mode for deaf users ---
def accessibility_output(result,lang="bn"):
    label=result.get("label") or result.get("candidate") or "unknown"
    text=label.replace("_"," ").upper()
    conf=result.get("confidence",0)
    banner="="*max(20,len(text)+8)
    return {"big_text":text,"confidence":conf,"unknown":result.get("unknown",False),
      "display":f"{banner}\n    {text}\n{banner}",
      "bn_hint":"বড় অক্ষরে দেখানো হচ্ছে" if lang=="bn" else "Shown in large text",
      "html":f'<div style="background:#0A1F44;color:#fff;font-size:64px;font-weight:800;'
             f'text-align:center;padding:40px;border:6px solid #C9A227;border-radius:20px">{text}</div>'}
