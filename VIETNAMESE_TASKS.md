# VTLP — Vietnamese specialist roadmap / v0.2 diagnostic

Long-term architecture and release gates: [VISION.md](VISION.md). The current checkpoint and all measurements below are unchanged by the positioning update.
See https://xulytiengviet.github.io/Student/ . Student is NOT yet trained for accent restoration or spell correction. Diagnostic on existing Reasoner checkpoint: 200 targets each, test-only gold left prefix and oracle location, candidates from train only; results in reports/vietnamese-diagnostic.json. Frequency 143/200 and 140/200, FP32 106/200 and 94/200, Trit 112/200 and 97/200. Baseline wins. No end-to-end results or protected-span generation guarantees. Do not ship neural ranker as default. Reproduce: with authorized converter and recovered licensed metadata, run python benchmark_vietnamese.py sentences_12k_metadata.jsonl --root /path/to/reasoner-v0.2/artifacts .
## Routing
1. Explicit protected literal spans (abbreviations, foreign, code, names, URL, numbers), preserve exact bytes. Never infer language from ASCII alone.
2. Confirm language; accent restoration candidates from unaccented key; spelling candidates from edit distance, Telex/VNI, OCR and phonological confusions. Keep original among candidates in real deployment. Current diagnostic oracle target does not implement complete routing.
3. Prefer frequency baseline or independently evaluated Nôm specialized model; Student optional experiment. Train ranker with right context, balanced hard negatives, identity/no-edit examples. Calibrate confidence on dev, test only once.
4. Explicitly accept candidate or abstain; only accepted Vietnamese text enters authorized converter. B27-G2P direct resolvePhone for known code; null retains code, manual review. No neural model needed for unambiguous known code. G2P emits phonemes, not audio or bitstream; downstream TTS or optical/acoustic transport must be independently implemented and measured.
## Benchmark contract
Fixed corpus/source-group splits; compare against frequency and external same-task models, record CER, WER, sentence exact, error-detection precision/recall, protected-span corruption, p50/p95 full latency, RAM, joule per sentence, coverage and PER for phonemes with independent references. Different model-card results are not head-to-head comparisons. G2P registry data rights review remains open. No claim of fastest.
## Sources
- Nôm fork: https://github.com/xulytiengviet/chukhongdau/tree/ef5726a88f09a335037d7617de598fb440f856e0 ; spell benchmark 150 samples word accuracy 0.7833, CUDA, 2026-05-03.
- B27-G2P: https://github.com/xulytiengviet/B27-G2P/tree/41c727e6f26df0cf50de259ace1e0553fe2646f5 ; SEA 16,878/19,440 reading entries; coverage is not PER.
- https://github.com/Hypernating/vn-diacritics-restore
- https://huggingface.co/GazTrab/LFM2.5-50M-Vietnamese
- https://huggingface.co/PhongAIVN/TinyMind-57M-vi
- https://huggingface.co/nbdaaa/t5-small-vietnamese
- https://huggingface.co/nrl-ai/vn-diacritic-small
- https://huggingface.co/nrl-ai/vn-spell-correction-base
Code MIT only; converter private; weights rights review; UD CC BY-SA 4.0. No raw data, model weights or converter redistributed.
