## Highlights

- **GLM-5.3-Flash** (EXL3 2.25 bits per weight, SAGE) on two GB10 nodes, version 3 (`glm53-flash-tp2-1m`: tensor parallel, the full 1,048,576-token window, 1 slot, port 8950, speculation, prefix cache and image input on), requalified on engine 0.1.4 (commit `5dc1d10c`) with a fresh full gate chain.
  - Gates: all passed. Exactness 68 of 68, including chunked prefill (512- and 256-token chunks) equal to whole prefill at five prompt lengths up to 1,047,682 tokens. Context needles 16 of 16 at 126,976, 258,048, 520,192 and 1,044,480 prompt tokens. Vision 3 of 3.
  - Speed on the release binary (two GB10s): 56.8 tok/s generation for one stream (median of 3 runs, each the median of 5 replies of 256 tokens, short context). Prompt speed 1,134 tok/s at 50% and 980 tok/s at 100% of the window (cold prompts of 524,309 and 1,044,466 tokens, about 462 and 1,065 s each, median of 3 runs).
  - Q200 184 of 200 (92.0%) at reasoning effort `xhigh`, greedy, with a 65,536-token text budget and 8,192 for BFCL. One client worker ran remote from the leader. 3 text replies ran to the budget and count as incorrect. GSM8K 77/80, HumanEval 39/40, IFEval 37/40, hard reasoning 19/20, BFCL hard-20 12/20. Every suite is at or above its floor.
  - v0.1.3 (version 2) measured 56.6 tok/s and 1,139 / 985 tok/s, with the same Q200 total and suite scores.
