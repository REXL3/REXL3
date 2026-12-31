# Tools

Send OpenAI-style function tools. The model may answer with `tool_calls`; you run the tools yourself and send each
result back as a `tool` message. The server never runs a tool.

## Request

```json
{
  "model": "<id>",
  "messages": [{"role": "user", "content": "What is the status of sample-unit?"}],
  "tools": [{"type": "function", "function": {
    "name": "get_status",
    "description": "Read the status of a unit.",
    "parameters": {"type": "object", "properties": {"unit": {"type": "string"}}, "required": ["unit"]}}}],
  "tool_choice": "auto",
  "max_tokens": 1024
}
```

| Field | Accepted |
| --- | --- |
| `tools` | A list of at most 64 tools, at most 1 MiB serialized. Each is `{"type": "function", "function": {...}}` |
| `function.name` | 1 to 64 bytes, unique within the request |
| `function.description` | String |
| `function.parameters` | JSON Schema object. It tells the model the arguments. With `strict: true` it also binds them |
| `function.response` | Optional object describing the return value, passed to the template as documentation |
| `function.strict` | Boolean or `null`. `true` holds the function's calls to its `parameters`: see "Strict tools" |
| `tool_choice` | `"auto"` (the default), `"none"`, `"required"` or one function. `"none"` hides the tools from the model for this request; the last two are under "Force a call" |
| `parallel_tool_calls` | Boolean. `true`, `null` or absent: every call the reply makes is returned. `false`: the reply ends at its first complete tool call |

The limits apply even with `tool_choice: "none"`.

Refusals, quoted:

| Request | Status | Message |
| --- | --- | --- |
| More than 64 tools | `413` | `tools is limited to 64 entries` |
| Tools larger than 1 MiB | `413` | `serialized tools exceed 1048576 bytes` |
| A tool whose `type` is not `function` | `400` | `tools[].type must be function` |
| A bad or too long name | `400` | `function.name must be a non-empty string of at most 64 bytes` |
| Two tools with one name | `400` | `duplicate tool function names are not supported` |
| `strict` that is no boolean | `400` | `function.strict must be a boolean` |
| `strict: true` with `parameters` that cannot be held | `400` | `function "f" cannot be strict: parameter "x": ...; leave out strict or send false` |
| `strict: true` from Inkling-2 | `400` | `a strict function is not supported for this model's tool-call syntax; leave out strict or send false` |
| Another field in a tool | `400` | `unsupported tool definition field` |
| Another `tool_choice` string | `400` | `tool_choice "any" is not supported; use auto, none, required or a function` |
| `tool_choice` with a function that is not in `tools` | `400` | `tool_choice names function "f", which is not in tools` |
| A forced call without tools | `400` | `tool_choice required or a named function needs a non-empty tools list` |
| A forced call from Inkling-2 | `400` | `tool_choice required or a named function is not supported for this model's tool-call syntax` |
| A forced call together with JSON output | `400` | `response_format json_object or json_schema together with a forced tool_choice is not supported` |

## Force a call

With `"auto"` the model decides whether it calls a tool. Two other values make the reply a call:

| `tool_choice` | The reply |
| --- | --- |
| `"required"` | One or more calls of any of the tools. With `parallel_tool_calls: false` exactly one |
| `{"type": "function", "function": {"name": "get_status"}}` | Exactly one call of that function |

The server holds the reply to the model's own call format, token by token:

- Every parameter in `required` is there and no undeclared one. `integer`, `number`, `boolean`, `object` and `array`
  values fit their schema.
- No text comes with the calls. A model that thinks still thinks first.
- `finish_reason` is `tool_calls`. It is `length` when `max_tokens` cuts the reply, and a cut call is not returned.
- Speculative decoding and the prefix cache stay on, and the reply is the same without them.

`GET /v1/models` lists the forms your model takes in `data[0].tool_choice`. Every model takes all four, except Inkling-2,
which takes `auto` and `none`.

## Strict tools

With `"strict": true` in a function, the `arguments` of every call to it fit its `parameters`. The model still decides whether it
calls, and its text and its reasoning stay free. Once it opens a call and names the function, the server holds the call token by token:

- Every parameter in `required` is there, none twice and no undeclared one, in any order.
- Each value fits its schema: types, `enum`, limits on numbers and lists, nested objects.
- A call that `max_tokens` cuts is not returned.
- Of a function without the mark, only the name is held.
- A call to a function your request does not offer stays text on most models.
- An example that the model writes out in full, with the name of an offered function, counts as a call, with or without the mark.

The mark is not written into the prompt, so the model reads the same text with and without it.

`parameters` must be a plain object of up to 64 declared `properties`; undeclared ones are refused whether or not
`additionalProperties` says so. Definitions under `$defs` work. What cannot be held is refused with a message that names the parameter:

- `pattern`, `minLength` or `maxLength` on a parameter that is a plain string. Only NemoChonk takes them. Inside a list or an
  object they work on every model.
- A parameter that takes any text or a limited number, such as `anyOf` of a string and an integer with a `minimum`. Only
  DeepSeek-V4.1 and NemoChonk tell the two apart.
- `additionalProperties: true`, or `anyOf` and the like, at the top of `parameters`.

`format` on a plain string is a note to the model and is not checked.

`uncapped_top_k` changes nothing in a request with a strict tool. `GET /v1/models` says in `data[0].strict_tools` whether your model
takes the mark. Every model does, except Inkling-2.

## Reply

```json
{"finish_reason": "tool_calls",
 "message": {"role": "assistant", "content": null,
             "tool_calls": [{"id": "call_...", "type": "function",
                             "function": {"name": "get_status", "arguments": "{\"unit\": \"sample-unit\"}"}}]}}
```

- `arguments` is a JSON object as a string. The server types each argument from your schema (`integer`, `number`,
  `boolean`, `object`, `array`, `null`, `string`); an argument not in the schema is read as JSON when it can be.
- `content` is `null` when the reply holds only calls, and holds the text when the model also wrote some.
- `finish_reason` is `tool_calls` when the reply ended after calling tools. A reply cut off by the token limit stays
  `length`, even with calls in it.
- In a stream, each complete call arrives as one `delta.tool_calls` chunk with its `index`, `id`, name and whole
  `arguments`.

With `tool_choice: "auto"`, a reply without calls is a normal answer. Do not make up a call for it.

## Sending results back

Append the assistant message exactly as it came (with its `tool_calls`), then one `tool` message per call:

```json
{"role": "tool", "tool_call_id": "call_...", "content": "{\"status\": \"idle\"}"}
```

Assistant `tool_calls` in the history may carry `arguments` as a JSON object string or as an object. A message other
than an assistant message with `tool_calls` is refused: `tool_calls requires an assistant message`.

## Tips

- Thinking helps some models choose and fill tools. The thinking page lists the models that think by default; the known
  issues page lists models that need thinking on for tool use.
- Never run model output as code. Check the function name against your own list, and parse and check the arguments
  before you use them.
