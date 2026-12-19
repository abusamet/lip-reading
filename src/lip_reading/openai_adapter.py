# SPDX-License-Identifier: MIT
# Author: Abu Samet Ibna Haque
"""Optional OpenAI adapter (model gpt-6.3-astra) for lip reading.

Privacy: video frames leave the device when this adapter is used.
Only send frames of a speaker who gave informed consent for cloud processing.
The API key is read from OPENAI_API_KEY env only — never hardcode it.
Verify the model id is available on your account before relying on it;
override with OPENAI_MODEL if needed.
"""
from __future__ import annotations
import base64, json, os, urllib.request

DEFAULT_MODEL="gpt-6.3-astra"
PRICE_INPUT_PER_1M=8.0    # USD, per user-provided pricing
PRICE_OUTPUT_PER_1M=40.0  # USD, per user-provided pricing
CONSENT_WARNING=("WARNING: frames will be sent to OpenAI's API. Only proceed with the "
 "speaker's informed consent for cloud processing. Local mode keeps everything on-device.")

def estimate_cost(input_tokens,output_tokens):
    return round(input_tokens/1e6*PRICE_INPUT_PER_1M+output_tokens/1e6*PRICE_OUTPUT_PER_1M,6)

def estimate_frame_tokens(n_frames,detail="low"):
    # Rough planning estimate only; actual billing depends on image size/detail.
    per=85 if detail=="low" else 765
    return n_frames*per+300  # + prompt overhead

def build_payload(frames_b64,model=DEFAULT_MODEL,lang="bn",transcript_hint=None):
    prompt=(f"You are a lip-reading assistant. The images are sequential video frames of a "
      f"consenting speaker's mouth/face. Language: {'Bangla' if lang=='bn' else 'English'}. "
      f"Transcribe what was most likely said. Reply ONLY as JSON: "
      f'{{"transcript": "...", "confidence": 0.0, "alternatives": ["..."], "visemes": ["..."]}}')
    if transcript_hint: prompt+=f" Context hint: {transcript_hint}"
    content=[{"type":"input_text","text":prompt}]
    for b in frames_b64:
        content.append({"type":"input_image","image_url":f"data:image/jpeg;base64,{b}"})
    return {"model":model,"input":[{"role":"user","content":content}]}

def parse_response(data):
    text=""
    if isinstance(data,dict):
        if data.get("output_text"): text=data["output_text"]
        else:
            for item in data.get("output",[]):
                for c in item.get("content",[]):
                    if c.get("type") in ("output_text","text"): text+=c.get("text","")
    try:
        parsed=json.loads(text[text.index("{"):text.rindex("}")+1])
    except Exception:
        return {"transcript":text.strip(),"confidence":0.0,"alternatives":[],"visemes":[],"raw":text}
    return {"transcript":parsed.get("transcript",""),"confidence":float(parsed.get("confidence",0)),
            "alternatives":parsed.get("alternatives",[]),"visemes":parsed.get("visemes",[])}

class OpenAILipReader:
    def __init__(self,api_key=None,model=None,dry_run=False,transport=None):
        self.api_key=api_key or os.environ.get("OPENAI_API_KEY")
        self.model=model or os.environ.get("OPENAI_MODEL",DEFAULT_MODEL)
        self.dry_run=dry_run; self.transport=transport
    @property
    def available(self): return bool(self.api_key) or self.dry_run
    def read_frames(self,frame_bytes_list,lang="bn",consent=False,transcript_hint=None):
        if not consent:
            return {"error":"consent_required","warning":CONSENT_WARNING,"fallback":"local"}
        frames_b64=[base64.b64encode(b).decode() for b in frame_bytes_list]
        payload=build_payload(frames_b64,self.model,lang,transcript_hint)
        est_in=estimate_frame_tokens(len(frames_b64))
        cost={"estimated_input_tokens":est_in,"estimated_cost_usd":estimate_cost(est_in,200),
              "pricing":"$8/$40 per 1M input/output tokens"}
        if self.dry_run or not self.api_key:
            return {"dry_run":True,"model":self.model,"payload_frames":len(frames_b64),
                    "transcript":"","confidence":0.0,"cost":cost,
                    "note":"Dry-run/no key: nothing sent. Use local viseme engine fallback."}
        if self.transport:
            data=self.transport(payload,self.api_key)
        else:
            req=urllib.request.Request("https://api.openai.com/v1/responses",
                data=json.dumps(payload).encode(),
                headers={"Content-Type":"application/json","Authorization":f"Bearer {self.api_key}"})
            with urllib.request.urlopen(req,timeout=120) as resp:
                data=json.loads(resp.read().decode())
        result=parse_response(data); result.update({"model":self.model,"cost":cost})
        usage=data.get("usage",{}) if isinstance(data,dict) else {}
        if usage:
            result["cost"]["actual_cost_usd"]=estimate_cost(usage.get("input_tokens",0),usage.get("output_tokens",0))
        return result

def read_with_fallback(frame_bytes_list,local_frames=None,lang="bn",consent=False,adapter=None):
    """Use OpenAI adapter when key+consent present, else local viseme engine."""
    adapter=adapter or OpenAILipReader()
    if adapter.api_key and consent:
        return {"source":"openai","result":adapter.read_frames(frame_bytes_list,lang=lang,consent=True)}
    from .core import demo_recognizer
    if local_frames:
        return {"source":"local","result":demo_recognizer().predict(local_frames),
                "warning":CONSENT_WARNING if not consent else "No OPENAI_API_KEY; local fallback."}
    return {"source":"local","result":None,"warning":"No key/consent and no local landmark frames provided."}
