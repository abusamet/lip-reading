# Research — Visual Speech Recognition (Dec 2026)

## State of the art
- Modern VSR/lip-sync pipelines: face landmark tracking (MediaPipe Face Mesh = 468 3D landmarks, ~32 lip/jaw points) → phoneme/viseme mapping (~14–22 viseme classes; /p,b,m/ share one closed-lips viseme) → sequence model/rendering. Sources: https://dev.to/jondavis/lip-sync-ai-explained-like-a-pipeline-how-dubbed-video-actually-gets-its-mouth-right-499d and https://www.dubbingjournal.com/articles/how-ai-lip-sync-works
- Cross-linguistic gap is large: a 2026 review reports ~94.1% on standard English benchmarks vs ~57.1% on Chinese benchmarks, driven by viseme ambiguity, speaker variability, and visual interference. https://ojs.imeti.org/index.php/AITI/article/view/16377/1937
- Keypoint/attention models report strong closed-set results (e.g. MIRACL-VC1), but open-vocabulary, speaker-independent lip reading remains hard. https://www.researchgate.net/publication/399043960_A_multistream_attention_based_neural_network_for_visual_speech_recognition_and_sign_language_understanding

## Bangla
- LipBengal (2024/2025): 150 speakers, 54 classes of Bengali phonemes/alphabets/symbols, Dhaka, uncontrolled conditions. https://pmc.ncbi.nlm.nih.gov/articles/PMC11750490/
- BenAV (2021): 50 Bengali words, 128 speakers, 26,300 utterances; baselines 98.70% / 82.5% in two configurations. https://researchoutput.csu.edu.au/en/publications/benav-a-bengali-audio-visual-corpus-for-visual-speech-recognition
- Early Bangla vowel viseme work used lip curvature + neural nets (87.3% on a small 3-vowel set). https://jtec.utem.edu.my/jtec/article/view/1586/2323
- Character-level Bangla VSR is far from solved (high charWER reported in 2026 preprint). https://www.researchsquare.com/article/rs-11207165/latest.pdf

## Gap this repo fills
No lightweight, zero-dependency, offline, Bangla+English landmark toolkit for prototyping: feature extraction, viseme maps, DTW phrase templates with unknown rejection, silent commands, subtitles, streaming, and accessibility output — without model downloads or cloud upload. It is a prototype layer you can later replace with a trained VSR model.

## Ethics
Consent first. Not surveillance/identification. Lip reading is inherently ambiguous; never use alone for legal/medical decisions.
