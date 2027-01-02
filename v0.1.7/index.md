# REXL3

REXL3 serves EXL3-quantized language models on NVIDIA GB10 machines through an OpenAI-compatible API.

Each release ships sealed runtimes: one per model, with its serving profiles, pinned model files, a launcher, and an
approval record that binds the bytes to the evidence that qualified them. Speculative decoding and the prefix cache are
always on, and their output is the same as plain decoding.

## Where to start

| You want to | Read |
| --- | --- |
| Run a model now | The quick start, under "User guide" |
| Understand each install step, or read `doctor` | Install and doctor |
| Call the API | The API reference |
| Fix a refusal | Troubleshooting, by error name |
| Know how it works | The technical pages |

## For agents

Every page has a plain Markdown twin: the page's address without the trailing slash, plus `.md`. The site root has
`llms.txt`, an index of every page with a one-line summary, and `llms-full.txt`, the whole user guide in one file.
The reference pages have JSON twins beside them.

## Licence

The engine, the launcher and these documents are AGPL-3.0-only. Model weights keep their own licences, named in each
runtime's model lock.
