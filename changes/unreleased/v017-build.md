## New features and improvements

- Added MiniCPM5-15B-A2.5B on one GB10: 262,144 tokens, 4 requests at once, thinking, tools and JSON, 108 tokens a second for one
  request. Contributed by @jwaynelowry (#252, #296).
- Qwen4-35B-A3B and CYBER-FROST-3.8 read images: up to 4 in a request, each up to 4,096 tokens (#296).
- `tool_choice` `required` and a named function are served, and a tool marked `"strict": true` gets only arguments that fit its schema.
  Inkling-2-Mini refuses both by name. `parallel_tool_calls` is accepted (#296).
- A chat request with a `json_schema` tells the model its schema in one line at the end of the prompt. NemoChonk and Inkling-2-Mini may
  think before a JSON answer; allow for the reasoning in `max_tokens` (#296).
- Every DeepSeek-V4.1 entry has a second choice that reads prompts in FP8, named like the default with `-fp8-prompts` at the end. It
  reads a prompt 13 to 19 % faster (#296).
- GLM-5.3-Flash goes on from the prompt cache when ten conversations take turns: the first token of a later turn comes after 1.2 to 1.4
  seconds instead of 15 to 20 (#296).
- Four agents with 115,000 tokens each run at once on Qwen4-35B-A3B. On later turns the first token comes after 3.3 seconds instead of 7
  to 8. When such prompts arrive at the same moment, the first reply starts later than before (#296).
- Replies with new text are written 20 to 24 % faster on Qwen3.8-Flash-Next and CYBER-FROST-3.8 (#296).
- LFM3-1.7B answers four requests at once at 769 tokens a second instead of 308. Contributed by @marco-jeffrey (#254, #296).
- LFM3-1.7B keeps up to 18 prompts in the cache instead of two, LFM3-VL-2B up to 16 (#296).
- Ling-3.1-Flash writes faster in long conversations: 26.6 tokens a second instead of 23.5 at 118,000 tokens (#296).
- The launcher checks a model many times faster: GLM-5.3-Flash in 11 seconds instead of 148. A machine that is ready is checked once,
  which saves 4.6 seconds in front of every start (#296).
- `"log_requests": true` in a site file writes one line to the server's log for each finished request, never its text (#296).
- `rexl3-quant encode --cold shrink` encodes experts that saw few calibration rows. Contributed by @jwaynelowry (#261, #296).

## Bug fixes

- Every value in a JSON reply is the model's own. Where the format allowed none of the model's 64 most likely tokens, the server took
  another one, so a reply could be valid JSON with a wrong value (#289, #296).
- Two-node DeepSeek-V4.1 serves sampling penalties, `logit_bias` and `uncapped_top_k` again. In v0.1.6 such a request could fail or stop
  the pair (#296).
- A failed link between two nodes no longer lets wrong text out: every model asks the link before it uses a step's result (#296).
- The chat prompts of RED-SNOW-5.3-Flash and DeepSeek-V4.1 are the ones their own code builds. RED-SNOW's lacked a token after
  earlier replies, and DeepSeek's spelled tool definitions differently (#296).
- A tool call without the outer `<tool_call>` tag is read as a call. Reported by @justincasey (#216, #296).
- Text sent to Ling-3.1-Flash as a list of parts reaches the model; a tool's result sent that way was left out (#296).
- Control words typed in a message to Nemotron-3.5-Super-VL stay text (#296).
- `prompt_logprobs` no longer fills the memory on LFM3 and two-node DeepSeek-V4.1 (#296).
- A server start asks the driver again when it refuses memory for a moment, for every request of memory (#296).
- `setup` names a model revision that Hugging Face no longer has, and says why a second node could not be reached over SSH.
  The first was reported by @Blackwellboy (#128, #296).

## Breaking changes and upgrade notes

- Qwen3.8-Flash-Next and Nemotron-3.5-Super-VL think by default, as their chat templates do. Raise a small `max_tokens`, or send
  `chat_template_kwargs: {"enable_thinking": false}` (#296).
- Qwen4-35B-A3B and DeepSeek-V4.1 read prompts exactly by default. Until now they rounded them to FP8, which changed some answers.
  Qwen4 reads prompts 6 to 7 % slower than with the rounding (#296).
- A timeout while a request is prepared or received has the code `request_timeout`, no longer a number (#296).

## Known issues

- `setup` refuses a model folder that holds the whole Hugging Face repository of a DeepSeek-V4.1 1214 pack or of RED-SNOW-5.3-Flash
  (`UNLISTED_MODEL_DIRECTORY`): these have extra folders, `encoding/` and `inference/`, or `ASSETS/`. Remove those folders from your
  copy. Models that the launcher downloads itself are not affected (#296).
