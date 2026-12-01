# Student — Vietnamese Tiny Language Processor (VTLP)

**Bộ xử lý ngôn ngữ tiếng Việt siêu nhẹ neural-symbolic**, chuyên chuẩn hóa chữ viết, lựa chọn CVNSS4.0 theo ngữ cảnh, kết nối ngữ âm, IoT và truyền thông Base27/Trit. Tiny Reasoning Model v0.2 is the current research checkpoint, not a production-ready processor.

[Website](https://xulytiengviet.github.io/Student/) · [Long-term architecture](VISION.md) · [Machine-readable contract](vtlp-contract.json) · [Model card](MODEL_CARD.md)

Symbolic-first, neural when needed, protected literal spans, explicit abstention, local-first. Unambiguous verified CVNSS input may bypass the neural model and use B27-G2P directly. The complete normalization router, task-specific ranker, native Trit runtime and IoT/transport adapters are roadmap items, not implemented capabilities.

Research prototype — Long Ngo. 396,960 trainable parameters, context 256, Base27+ tokenizer (27 core symbols, 256 literal byte IDs, BOS/EOS/PAD), FP32 baseline and ternary QAT (scaled -1/0/+1 linear matrices, FP32 embeddings/norms). Not a general reasoning model.

## Measured pilot (2026-11-30)
CPU, seed 42, batch 8, 90 FP32 steps + 30 QAT steps. Recovered 12k metadata corpus: 3,296 eligible UD Vietnamese-VTB sentences (1382 train, 1120 dev, 794 test), 8,704 Wikipedia candidates excluded pending article provenance. 0 normalized exact duplicates, 100% exact codec round-trip on eligible rows, 47,113 converted spans, 23,970 literal spans excluding spaces. Train 110,416 IDs including boundaries.
| Run | Dev PPL | Test PPL |
|---|---:|---:|
| Untrained | 279.4175 | not evaluated |
| FP32 | 27.2865 | 25.7735 |
| Trit QAT | 25.2900 | 23.9099 |

Trit payload 280,408 bytes excluding NPZ/manifest overhead; FP32 parameter payload 1,587,840 bytes. QAT got extra steps; this is not a controlled claim that ternary improves quality. No teacher distillation yet.

## Data and rights
UD Vietnamese-VTB: https://github.com/UniversalDependencies/UD_Vietnamese-VTB (CC BY-SA 4.0, attribution and share-alike for adapted data). Recovered metadata is from prior Stage1 corpus, not identical to current upstream. CLC VTB and VCor excluded until rights and source files verified; 50K candidate not fully cleared. No raw corpus or proprietary converter committed. Code license does not apply to data or checkpoints. Checkpoint redistribution terms need review. Converter 5.0 Audit-Safe is a private user-supplied dependency (Long Ngo); do not publish it.

## Local training
Node 22+ and Python with PyTorch 2.10 and NumPy. Set CVNSS_CONVERTER to authorized local converter file. Run:
```sh
node prepare.cjs /path/to/sentences_12k_metadata.jsonl
python train.py --steps 90 --qat-steps 30 --batch 8
```
Conservative literal policy: ASCII words, abbreviations, mixed case, URLs and failed round-trips stay literal; eligible lowercase Vietnamese syllables use CVNSS. Language identification is heuristic, not a guarantee for accented foreign words; PROTECTED_TERMS JSON array overrides. No private converter or original corpus included.

## Reasoner v0.2
See [REASONER.md](REASONER.md) for verified predicate SFT, measured results, limitations and typed IR CLI. Research checkpoint, not general reasoning Stable.

## Vietnamese specialist / model site
[Student website](https://xulytiengviet.github.io/Student/) · [Vietnamese tasks and benchmark](VIETNAMESE_TASKS.md). Existing v0.2 checkpoint diagnostic: frequency baseline wins; no end-to-end restoration or spell correction claims. Direct B27-G2P demo bypasses model inference. No new weights trained or published.

## Student Nano / ESP32-S3 experimental port
[Firmware and Vietnamese instructions](https://github.com/xulytiengviet/vLLM-ESP32-S3/tree/main/student-nano): 396K, context 256, 16-bit IDs, flash-resident ternary weights, INT4 KV-cache, local WiFi. Host fixture passes; hardware build and 384 KiB system budget / 9.33–20 token/s pending validation. Authorized local weights only; no proprietary converter on device.
