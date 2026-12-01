# Student — Vietnamese Tiny Language Processor (VTLP)

Version of architecture charter: 1.0 (2026-12-01). Maintainer: Long Ngo.
Current model: Student-396K Reasoner v0.2, research only. This charter is not a weight release or certification.

## Mission
Vietnamese-first, symbolic-first, neural when needed, edge-first. The processor normalizes Vietnamese text, resolves CVNSS4.0 candidates from context, and exposes confirmed representations for phoneme compilation and Base27/Trit data transport. CVNSS4.0 is a written-language intermediate representation, not a proof of semantic equivalence or private model reasoning. Typed task IR is a separate layer.

## Fixed model budget
- Strictly below 500,000 trainable parameters; present 396,960.
- 256 token context; Base27+ vocabulary 286 (27 core, 256 bytes, 3 control).
- FP32 reference and scaled ternary QAT; present packed payload 280,408 B, excludes metadata, runtime and caches.
- Core symbol mapping and weight quantization are independent. No native ternary speed claim.

## Processing contract (target; not a complete implementation)
1. Preserve raw text and explicit protected span offsets; copy protected spans byte-for-byte. Never classify all ASCII as Vietnamese or all ASCII as foreign. Ambiguous code-mixed text requires annotation or review. Use reversible metadata or literal bytes when codec round-trip is uncertain.
2. Generate candidates for missing accents, spelling, OCR, and CVNSS ambiguity; include original as a no-edit option. Use right and left context when training a specialized ranker. Existing model is only an experimental left-context scorer.
3. Rank using measured baseline or authorized Teacher fallback until Student exceeds it; calibrate on dev, not test. Return accepted, needs_review, or unchanged, including reason and provenance. Do not accept based solely on high model probability. Verification of spelling validity is not proof of intended meaning.
4. Compile confirmed Vietnamese spans with authorized converter. Preserve all unresolved candidates and original text; do not silently apply canonical choices to ambiguous data.
5. For confirmed, unambiguous CVNSS input, bypass neural inference; B27-G2P resolvePhone returns phone or reason. Retain original code on null. No inferred pronunciation without opt-in. Phone sequence is not audio.
6. Downstream applications own ASR/TTS alignment, waveform generation, framing, error correction and integrity. Transport must preserve raw literal bytes; no lossy conversion without explicit consent.

## Interoperability
- Chữ không dấu / Nôm: https://xulytiengviet.github.io/chukhongdau/ — external normalization baseline, licensed Teacher/fallback candidate; production adapter not implemented.
- B27-G2P: https://xulytiengviet.github.io/B27-G2P/ — existing browser lookup demo; direct SDK, rights and independent PER review remain.
- Base27/Trit: core mapping implemented in base27.py. Wire framing, FEC and IoT runtime are separate future components; no claim of direct transport compatibility.
- QRtransfer: https://github.com/xulytiengviet/QRtransfer — potential downstream integration, not implemented or measured here.

## Release gates (targets, not measured achievements)
- Same-source-group train/dev/test split; freeze evaluation protocol, include naturally occurring errors and code-mixed input; retain independent OOD. Compare frequency, rule and same-task neural baselines on the same corpus and hardware.
- Restoration word accuracy >=95%; report CER, WER and sentence exact match.
- Correction precision >=95%, report recall, F1, no-edit false positive rate and coverage; do not improve precision by abstaining everywhere.
- 100% byte preservation for explicitly protected spans on frozen regression suite; report actual detection recall separately. Ambiguous CVNSS must have explicit abstain or tagged lossless representation.
- Ranker exceeds frequency baseline on held-out and OOD. Current single-syllable diagnostic is below frequency baseline. No end-to-end results yet.
- Independent phoneme references, profile-specific PER and coverage; end-to-end p50/p95 latency, peak RAM and energy for CPU, WASM and target MCU; no claim of fastest.
- Rights review: MIT original Student code only. Converter 5.0 proprietary. UD CC BY-SA 4.0 attribution/derived data terms; VCor/50K unresolved. Review weights, Teacher outputs, registry redistribution and dependencies independently.

## Milestones (no delivery dates)
v0.2: existing research baseline and evidence.
v0.3: task-specific candidate ranker, balanced negatives, no-edit and calibrated confidence, unchanged budget.
v0.4: typed normalization API, adapters and end-to-end evaluation.
v0.5+: Rust/WASM/native Trit and IoT/transport integration experiments.
v1.0: only after all applicable release gates have evidence and licensing clearance.

See [MODEL_CARD.md](MODEL_CARD.md), [VIETNAMESE_TASKS.md](VIETNAMESE_TASKS.md), [DATA_CARD.md](DATA_CARD.md), [vtlp-contract.json](vtlp-contract.json).
