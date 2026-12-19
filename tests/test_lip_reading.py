import json,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]/"src"))
from lip_reading.core import *
from lip_reading.advanced import *

class T(unittest.TestCase):
 def setUp(self): self.r=demo_recognizer()
 def test_mouth20(self): self.assertEqual(len(mouth_points(synthetic_frames([0.3])[0])),20)
 def test_468(self):
  frame=[[0.5,0.5]]*468
  for i in MEDIAPIPE_LIPS: frame[i]=[0.4+0.001*i%0.2,0.6]
  self.assertEqual(len(mouth_points(frame)),len(MEDIAPIPE_LIPS))
 def test_68(self): self.assertEqual(len(mouth_points([[i/100,0.5] for i in range(68)])),20)
 def test_bad_frame(self):
  with self.assertRaises(ValueError): mouth_points([[0,0]]*3)
 def test_features_open(self):
  f=extract_features(synthetic_frames([0.55])[0]); self.assertGreater(f.aspect,0.4); self.assertGreater(f.openness,0.8)
 def test_features_closed(self):
  f=extract_features(synthetic_frames([0.05])[0]); self.assertLess(f.aspect,0.1)
 def test_vector_len(self): self.assertEqual(len(extract_features(synthetic_frames([0.3])[0]).vector()),5)
 def test_seq_delta(self):
  s=sequence_features(synthetic_frames([0.1,0.5])); self.assertEqual(len(s[0]),10); self.assertEqual(s[0][5:], [0.0]*5)
 def test_load_json(self): self.assertEqual(len(load_landmarks(json.dumps(synthetic_frames([0.3],frames=4)))),4)
 def test_load_dict(self): self.assertEqual(len(load_landmarks(json.dumps({"frames":synthetic_frames([0.3],frames=2)}))),2)
 def test_load_csv(self):
  csv_text="frame,x,y\n0,0.4,0.6\n0,0.6,0.6\n1,0.4,0.61\n"
  self.assertEqual(len(load_landmarks(csv_text)),2)
 def test_en_visemes(self): self.assertIn("BILABIAL",text_to_visemes("mama"))
 def test_en_th(self): self.assertEqual(text_to_visemes("th")[0],"DENTAL")
 def test_bn_visemes(self): self.assertIn("BILABIAL",text_to_visemes("মা","bn"))
 def test_bn_vowel_sign(self): self.assertIn("OPEN_VOWEL",text_to_visemes("মা","bn"))
 def test_classify_closed(self): self.assertEqual(classify_viseme(extract_features(synthetic_frames([0.04])[0])),"BILABIAL")
 def test_classify_open(self): self.assertEqual(classify_viseme(extract_features(synthetic_frames([0.6])[0])),"OPEN_VOWEL")
 def test_viseme_seq_collapse(self):
  seq=viseme_sequence(synthetic_frames([0.05,0.05,0.6])); self.assertEqual(seq[0],"BILABIAL")
 def test_dtw_same(self):
  s=sequence_features(synthetic_frames([0.1,0.5])); self.assertAlmostEqual(dtw(s,s),0,places=6)
 def test_dtw_diff(self):
  a=sequence_features(synthetic_frames([0.05])); b=sequence_features(synthetic_frames([0.6]))
  self.assertGreater(dtw(a,b),0.05)
 def test_predict_hello(self):
  r=self.r.predict(synthetic_frames(DEMO_PHRASES["hello"],noise=0.002,seed=42))
  self.assertEqual(r["candidate"],"hello")
 def test_predict_dhonnobad(self):
  r=self.r.predict(synthetic_frames(DEMO_PHRASES["dhonnobad"],noise=0.002,seed=42))
  self.assertEqual(r["candidate"],"dhonnobad")
 def test_confidence_range(self):
  r=self.r.predict(synthetic_frames(DEMO_PHRASES["yes"])); self.assertTrue(0<=r["confidence"]<=1)
 def test_unknown_rejection(self):
  r=PhraseRecognizer(unknown_threshold=0.01).train("x",synthetic_frames([0.05]))
  self.assertTrue(r.predict(synthetic_frames([0.65]))["unknown"])
 def test_ranked(self): self.assertEqual(len(self.r.predict(synthetic_frames([0.3]))["ranked"]),len(DEMO_PHRASES))
 def test_model_roundtrip(self):
  r2=PhraseRecognizer.from_json(self.r.to_json())
  self.assertEqual(r2.predict(synthetic_frames(DEMO_PHRASES["no"]))["candidate"],"no")
 def test_synthetic_count(self): self.assertEqual(len(synthetic_frames([0.2,0.4],frames=17)),17)
 def test_ppm_p3(self):
  data=b"P3\n2 2\n255\n255 0 0 0 0 0 0 0 0 255 255 255\n"
  w,h,m,px=parse_ppm(data); self.assertEqual((w,h), (2,2))
 def test_ppm_proxy(self):
  px=" ".join(["10 10 10"]*100); data=f"P3\n10 10\n255\n{px}\n".encode()
  self.assertGreater(ppm_mouth_proxy(data)["openness_proxy"],0.5)
 def test_ppm_seq(self):
  px=" ".join(["200 180 160"]*100); data=f"P3\n10 10\n255\n{px}\n".encode()
  self.assertEqual(analyze_ppm_sequence([data,data])["frames"],2)
 def test_dataset_consent(self):
  d=build_dataset([{"label":"a","speaker":"s1","consent":True},{"label":"a","speaker":"s2","consent":False}])
  self.assertEqual(d["stats"]["rejected"],1)
 def test_dataset_split(self):
  samples=[{"label":"a","speaker":f"s{i}","consent":True} for i in range(8)]
  d=build_dataset(samples); self.assertEqual(len(d["train"])+len(d["test"]),8)
 def test_metrics_perfect(self): self.assertEqual(classification_metrics(["a","b"],["a","b"])["accuracy"],1)
 def test_metrics_f1(self): self.assertIn("f1",classification_metrics(["a","b"],["a","a"])["per_label"]["a"])
 def test_confusion(self): self.assertEqual(confusion_matrix(["a"],["b"])["matrix"]["a"]["b"],1)
 def test_wer(self): self.assertEqual(wer("hello world","hello"),0.5)
 def test_cer(self): self.assertGreater(cer("hello","hallo"),0)
 def test_privacy(self): self.assertTrue(any("consent" in n for n in PRIVACY_NOTES))
 # advanced
 def test_diarize(self):
  d=diarize({"face1":synthetic_frames([0.05,0.6,0.05,0.6]),"face2":synthetic_frames([0.1,0.1])})
  self.assertEqual(d["speakers"],2); self.assertEqual(d["dominant"],"face1")
 def test_emotion(self): self.assertIn("top_hint",emotion_hints(synthetic_frames([0.1,0.5])))
 def test_silent_command(self):
  r=SilentCommandMode().interpret(synthetic_frames(COMMAND_PATTERNS["ha"],noise=0.001,seed=5))
  self.assertEqual(r["candidate"],"ha")
 def test_silent_unknown_action(self):
  r=SilentCommandMode().interpret(synthetic_frames([0.65,0.65,0.65]))
  self.assertIn(r["action"],["ASK_REPEAT","EXECUTE_AFTER_CONFIRM"])
 def test_subtitles_srt(self):
  srt=subtitles_from_visemes([{"start_frame":0,"end_frame":25,"text":"hello"}])
  self.assertIn("00:00:00,000 --> 00:00:01,000",srt)
 def test_subtitles_frames(self):
  out=subtitles_from_frames(synthetic_frames(DEMO_PHRASES["hello"],frames=50),self.r,window=50)
  self.assertIn("hello",out["srt"])
 def test_lipsync(self):
  r=lip_sync_score(synthetic_frames([0.05,0.55,0.15]),"mama"); self.assertTrue(0<=r["score"]<=1)
 def test_augment_speed(self): self.assertLess(len(augment_frames(synthetic_frames([0.3],frames=20),speed=2)),20)
 def test_augment_noise(self): self.assertEqual(len(augment_frames(synthetic_frames([0.3],frames=5))),5)
 def test_cross_validate(self):
  samples=[]
  for label,pat in list(DEMO_PHRASES.items())[:3]:
   for s in range(3): samples.append((label,synthetic_frames(pat,noise=0.001*s,seed=s+1)))
  cv=cross_validate(samples,k=3); self.assertGreaterEqual(cv["mean_accuracy"],0.6)
 def test_export_import(self):
  r2=import_model(export_model(self.r)); self.assertEqual(sorted(r2.templates),sorted(self.r.templates))
 def test_export_bad(self):
  with self.assertRaises(ValueError): import_model('{"format":"x"}')
 def test_streaming(self):
  st=StreamingRecognizer(self.r,window=24,min_frames=10); out=None
  for f in synthetic_frames(DEMO_PHRASES["hello"]): out=st.push_frame(f)
  self.assertTrue(out["ready"]); self.assertEqual(out["candidate"],"hello")
 def test_streaming_not_ready(self):
  st=StreamingRecognizer(self.r); self.assertFalse(st.push_frame(synthetic_frames([0.3])[0])["ready"])
 def test_accessibility(self):
  out=accessibility_output({"label":"dhonnobad","confidence":0.9})
  self.assertIn("DHONNOBAD",out["display"]); self.assertIn("64px",out["html"])
 def test_bn_commands_map(self): self.assertEqual(BANGLA_COMMANDS["sahajjo"],"HELP")
if __name__=="__main__": unittest.main()

class OpenAIAdapterT(unittest.TestCase):
 def test_cost(self):
  from lip_reading.openai_adapter import estimate_cost
  self.assertEqual(estimate_cost(1_000_000,1_000_000),48.0)
 def test_consent_required(self):
  from lip_reading.openai_adapter import OpenAILipReader
  r=OpenAILipReader(api_key="test-key").read_frames([b"img"],consent=False)
  self.assertEqual(r["error"],"consent_required")
 def test_dry_run_no_network(self):
  from lip_reading.openai_adapter import OpenAILipReader
  r=OpenAILipReader(dry_run=True).read_frames([b"a",b"b"],consent=True)
  self.assertTrue(r["dry_run"]); self.assertEqual(r["model"],"gpt-6.3-astra")
 def test_mock_transport(self):
  from lip_reading.openai_adapter import OpenAILipReader
  def fake(payload,key):
   assert payload["model"]=="gpt-6.3-astra"
   return {"output_text":'{"transcript":"dhonnobad","confidence":0.82,"alternatives":[],"visemes":["DENTAL"]}',
           "usage":{"input_tokens":1000,"output_tokens":100}}
  r=OpenAILipReader(api_key="test-key",transport=fake).read_frames([b"x"],consent=True)
  self.assertEqual(r["transcript"],"dhonnobad"); self.assertIn("actual_cost_usd",r["cost"])
 def test_parse_plain(self):
  from lip_reading.openai_adapter import parse_response
  self.assertEqual(parse_response({"output_text":"hello"})["transcript"],"hello")
 def test_fallback_local(self):
  from lip_reading.openai_adapter import read_with_fallback,OpenAILipReader
  import os
  old=os.environ.pop("OPENAI_API_KEY",None)
  try:
   r=read_with_fallback([],local_frames=synthetic_frames(DEMO_PHRASES["hello"]),
       adapter=OpenAILipReader(api_key=None))
   self.assertEqual(r["source"],"local")
  finally:
   if old: os.environ["OPENAI_API_KEY"]=old
