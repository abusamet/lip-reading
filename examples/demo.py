import sys; sys.path.insert(0,'src')
from lip_reading import demo_recognizer, synthetic_frames
from lip_reading.core import DEMO_PHRASES
r=demo_recognizer()
print(r.predict(synthetic_frames(DEMO_PHRASES['dhonnobad'],noise=0.002,seed=9)))
