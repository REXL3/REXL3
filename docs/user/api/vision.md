# Images

Profiles that accept images take them inline, in a `user` message's content parts, as a base64 `data:` URI.

## Which profiles accept images

From each runtime's `profile.json` (`capabilities.images`):

| Model | Profiles with images |
| --- | --- |
| Qwen3.8-27B, Qwen4-35B-A3B, CYBER-FROST-3.8 | yes |
| GLM-5.3-Flash | one node and two nodes |
| RED-SNOW-5.3-Flash | two nodes only (the one-node profile runs without vision) |
| NemoChonk-Nano-95B-A7B | yes |
| NemoChonk-Flash-422B-A24B | the profile with 262,144 tokens (the one with 1,048,576 has no memory left for the vision tower) |
| Inkling-2-Mini, LFM3-VL-2B, MiniCPM-V-4.7, Nemotron-3.5-Super-VL | yes |
| Qwen3.8-Flash-Next | no (its pack has no vision tower) |
| DeepSeek-V4.1-Flash-1017 and -1214 | no (they read test colours wrong) |
| LFM3-1.7B, Ling-3.1-Flash-1019, MiniCPM5-15B-A2.5B | no (text-only models) |

A profile without images refuses an image part:

```text
messages[<i>].content[<j>]: `image_url` input is not supported by this server (it was started without image support); send text only
```

No released profile accepts video or audio.

## Request

```json
{"role": "user", "content": [
  {"type": "text", "text": "What colour is the large shape?"},
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,<...>"}}]}
```

- Formats: PNG, JPEG and WebP, detected from the bytes. Animated images are refused.
- The URI must be base64: `data:image/<type>;base64,<data>`.
- Transparent areas are placed on white. A JPEG or WebP orientation tag is applied.
- Remote image URLs (`https://...`) are refused unless the operator started the server with `--image-urls on`. No
  released profile does.
- Very small test images have been misread. Judge image support on a normal-sized picture.

## Limits

| Limit | Default | Refusal |
| --- | --- | --- |
| Images per request | 4 | `at most 4 images per request` |
| Encoded bytes per image | 10 MiB | ``messages[<i>].content[<j>]: image is larger than 10485760 bytes`` |
| Tokens one image may occupy after resizing | 4,096 (`--max-image-tokens`) | ``messages[<i>].content[<j>]: the image would occupy <n> tokens (<w>x<h> after resizing); the limit is <limit>`` |
| Decoded size | 2^26 pixels | `messages[<i>].content[<j>]: unsupported image: <w>x<h> exceeds the decoded size limit` |

An image also uses tokens of the window. A model family can resize images in its own way; the refusal names the limit
that applied.

**Inkling-2-Mini cannot read text in images in v0.1.7.** It sees colours, shapes and positions, but not words, whatever their size. The fix comes
with the next update; until then, use another model for images with text. It also shrinks every image to at most 256 tokens instead of refusing it: a
1920 x 1080 screenshot is read at 640 x 360.

Other refusals, quoted:

| Cause | Message |
| --- | --- |
| A remote URL while remote fetch is off | `messages[<i>].content[<j>]: remote image fetch is disabled; --image-urls off` (some model families answer `messages[<i>].content[<j>]: unsupported image: only data: URIs are accepted for images (remote fetch is disabled)`) |
| Not base64 | `messages[<i>].content[<j>]: unsupported image: only base64 data URIs are accepted` |
| GIF, BMP, TIFF, HEIC, SVG or another format | `messages[<i>].content[<j>]: unsupported image: only PNG, JPEG and WebP images are supported` |
| The literal image placeholder token typed into a message | `the prompt has <n> image placeholders but <m> images were sent (the literal text <token> is not allowed in messages)` |

Each of these is a `400`, except a data URI larger than the size limit before decoding, which is `413` with
``messages[<i>].content[<j>]: image URL exceeds size limit``.
