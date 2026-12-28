# oms-provider-ollama

Ollama provider for [OMS](https://github.com/Oh-My-Soup/oms-next). It streams replies, thinking and tool calls from the native `/api/chat` API of a local or hosted Ollama server.

## Use

```bash
oms-next module enable ollama --apply
```

Select it with `--provider ollama`. The default model is `qwen3:32b`. A local server needs no API key.

| Variable | Purpose |
| --- | --- |
| `OLLAMA_HOST` | Optional. Server URL including `http://` or `https://`. Replaces `http://127.0.0.1:11434` |
| `OLLAMA_BASE_URL` | Optional. Used when `OLLAMA_HOST` is not set |
| `OLLAMA_API_KEY` | Optional. Bearer token |

## Behavior

- Replies are streamed line by line as they arrive. `timeout_ms` limits the wait for each attempt without new data; request timeouts are not retried so long model loads are not restarted.
- Chat requests set `truncate: false` so servers that honor the flag reject oversized prompts rather than silently dropping older messages. OMS can compact and retry once per turn step. If the prompt still exceeds the window, the turn fails. This flag does not set or discover `num_ctx`.
- Before any assistant output delta is emitted, transient HTTP failures (`408`, `424`, `429`, `502`, `503`, `504`, `529`, plus `500` on `https://ollama.com` only), pre-delta disconnects, and benign empty completions are retried under `OllamaChatConfig::retry_policy`, so a turn can wait across multiple attempts before failing. Exhausted HTTP errors and context-length rejections map to structured `SdkError::ProviderRejected` for runtime fallback and auto-compaction.
- Canonical `ImageRef` blocks in both user messages and tool results are resolved via `ImagePayloadResolver` into Ollama's native `message.images` raw base64 array when vision is enabled. One request has at most 20 images and 28 MiB of them after base64 encoding, newest first. An image is sent as `[image_ref: ...]` placeholder text when it does not fit, when no resolver is configured, when `supports_vision` is `Some(false)`, or when it has an unsupported MIME type or is empty, missing, oversized or not content-addressed. A digest mismatch is an error.
- `ModelRequestOptions` sampling overrides (`temperature`, `top_p`, `top_k`, `max_output_tokens`, `stop_sequences`) map into Ollama's `options` object. `keep_alive` is only sent when explicitly configured on `OllamaChatConfig` so server-side `OLLAMA_KEEP_ALIVE` is preserved.
- Ollama matches tool results by their order, so calls without an ID keep none and results follow the order of the calls.
- Memory is sent as user messages. Recall for the current turn is placed before the last user message, so that the prompt cache of the older history stays valid. Only system instructions have the system role.

## Permissions

- Network: `http://127.0.0.1:11434`, `https://ollama.com`
- Secret: `ollama-api-key`, for `https://ollama.com`

These are the manifest defaults. `oms-next` connects to the configured endpoint, including a custom one, and sends the credential there.

## Development

Requires Rust 1.100.1. Clone `oms-contracts`, `oms-engine` and `oms-platform` next to this repo.

```bash
cargo test
```

## License

[MIT](LICENSE)
