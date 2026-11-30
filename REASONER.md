# Student-396K Reasoner v0.2 — research checkpoint
396,960 parameters, Base27+ 286, context 256, FP32 450 steps + Trit QAT 100 steps, continued from pilot checkpoint. First QAT attempt interrupted; restarted from FP32 with seed 44. Teacher is executable predicates, not a large language model. Seven operations: lt, eq, even, and, or, xor, nested. 739 train, 88 dev, 93 test, 230 OOD. Test exact match: 0/93 before SFT, 71/93 FP32, 70/93 Trit. Majority false 68/93 (73.12%); OOD 46/230 and 69/230 vs majority false 161/230 (70%). Thus no robust generalization claim. Boolean OOD repeats expressions with alternate template; numeric OOD also shifts number range. Replay UD validation PPL 27.2865 -> 17.4212 -> 17.6628. No external LLM used yet. Weights, proprietary converter and raw corpus not in GitHub. VCor and 50K not cleared.
## Reproduce
Set CVNSS_CONVERTER to the authorized local 5.0 converter, prepare UD replay as README. Use UTF-8 shell:
```sh
python reasoning_data.py | node encode_reasoning.cjs > data.json
python -m unittest test_reasoner -v
python reasoner.py --data data.json --checkpoint /path/to/pilot/student-fp32.pt --replay data/prepared --qat 0 > run.log
python resume_qat.py --replay data/prepared --steps 100
python verified_reasoner.py lt 7 9 --mode trit
python verified_reasoner.py eq 29 29 --fallback
```
Verifier returns verified_neural only if generated tokens agree with independent predicate evaluation, rejected otherwise; optional symbolic_fallback is explicitly labeled. Input is typed IR, not unrestricted text parsing. Large teacher can propose operation and integer operands, but external teacher training is not implemented. Payload 280408 bytes; packed loader max logit discrepancy 2.861e-6; reconstructs FP32, not native Trit kernel. Code MIT only. Short truth labels, not internal reasoning traces.
