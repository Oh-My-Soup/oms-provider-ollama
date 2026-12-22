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

- Replies are streamed line by line as they arrive. `timeout_ms` limits the time without new data.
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
