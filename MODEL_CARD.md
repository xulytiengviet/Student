# Student — Vietnamese Tiny Language Processor (VTLP)

Current checkpoint: Student-396K Reasoner v0.2 (research). Long-term role: Vietnamese neural-symbolic text normalization, contextual CVNSS4.0 candidate selection and interoperability with B27-G2P and Base27/Trit edge systems. See [VISION.md](VISION.md) and [vtlp-contract.json](vtlp-contract.json).

## Measured versus intended use

- Current: FP32/ternary QAT language model and typed predicate verifier. On v0.2 diagnostic (oracle single-syllable target, 200 samples/task), Trit accent accuracy 56%, deletion repair 48.5%; frequency baseline 71.5% / 70%. Not end-to-end. Logic test 70/93 Trit; OOD 69/230, below majority baseline 161/230. See reports; no robust general reasoning claim.
- Intended: specialized normalization/candidate ranking with abstention, protected literal spans, phoneme lookup for confirmed codes, optional downstream edge transport. No task-specific restoration or correction checkpoint yet. No deployed ASR/TTS, modem, or MCU performance claim.
- Out of scope: unrestricted chat, autonomous modification of sensitive documents, guaranteed language detection or waveform generation. Code MIT; private converter and data/weight terms are separate.

## Architecture
396,960 parameters; 4 layers, d=96, 4 heads, FF=256, context 256, tied embeddings and output head. Base27 core 0–26 (a–z and space); raw UTF-8 byte IDs 27–282; BOS 283, EOS 284, PAD 285. Case and ASCII words preserved conservatively; only reversible lowercase accented words encoded. Accented foreign word detection remains heuristic; explicit protected terms are supported.
FP32 training followed by ternary weight QAT with straight-through estimator. Export packs 5 ternary values per byte, scale per matrix; embeddings, positions and norms FP32. Not BitNet's exact architecture; no accelerated ternary kernel. No proven instruction following, reasoning, or general language competence. Test PPL reflects same tokenizer only. Checkpoints are local research artifacts, not publicly released until rights review.
