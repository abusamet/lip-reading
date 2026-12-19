# SPDX-License-Identifier: MIT
# Author: Abu Samet Ibna Haque
import argparse, json, sys
from .core import *

def main(argv=None):
    p=argparse.ArgumentParser(prog="lip-reading",description="Landmark-based lip reading prototype (Bangla+English)")
    sub=p.add_subparsers(dest="cmd",required=True)
    sub.add_parser("demo")
    v=sub.add_parser("visemes"); v.add_argument("text"); v.add_argument("--lang",choices=["en","bn"],default="en")
    f=sub.add_parser("features"); f.add_argument("file")
    pr=sub.add_parser("predict"); pr.add_argument("file",help="landmark JSON/CSV; demo templates")
    e=sub.add_parser("evaluate"); e.add_argument("--true",required=True); e.add_argument("--pred",required=True)
    a=p.parse_args(argv)
    if a.cmd=="demo":
        r=demo_recognizer(); out={}
        for label,pat in DEMO_PHRASES.items():
            out[label]=r.predict(synthetic_frames(pat,noise=0.002,seed=99))
        print(json.dumps(out,indent=2,ensure_ascii=False))
    elif a.cmd=="visemes":
        seq=text_to_visemes(a.text,a.lang); print(json.dumps({"text":a.text,"visemes":seq},ensure_ascii=False,indent=2))
    elif a.cmd in ("features","predict"):
        frames=load_landmarks(open(a.file,encoding="utf-8").read())
        if a.cmd=="features":
            print(json.dumps({"frames":len(frames),"visemes":viseme_sequence(frames,smooth=3),
              "first":extract_features(frames[0]).__dict__},indent=2))
        else: print(json.dumps(demo_recognizer().predict(frames),indent=2))
    elif a.cmd=="evaluate":
        yt=a.true.split(","); yp=a.pred.split(",")
        print(json.dumps(classification_metrics(yt,yp),indent=2))
    return 0
if __name__=="__main__": sys.exit(main())
