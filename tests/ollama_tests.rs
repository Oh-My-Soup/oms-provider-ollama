//! Comprehensive integration & security test suite for `oms-provider-ollama`
//! (RFC-0001 v5 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5).

#![forbid(unsafe_code)]
#![allow(clippy::let_underscore_must_use, reason = "test code")]

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use oms_contracts::{
    ApprovalSeverity, AttemptId, AuthorizationDomain, BranchId, CanonicalMessage, CapabilitySpec,
    ContentBlock, ContentDigest, ContractSlot, MessageRole, ModuleManifest, ModuleTransport,
    MountMode, NetworkProtocol, ProviderAccountAffinity, ProviderEvent, ProviderFinishReason,
    ProviderRequestPlan, RedirectPolicy, RunId, SchedulingClass, SecretHandleId, SessionId,
    SpeculationClass, ToolDescriptor, ToolOutcome, ToolOutput, ToolResultBlock, TrustClass, TurnId,
};
use oms_provider_ollama::{
    FixedClock, LogicalCallIdAllocator, MalformedCorrelationKind, NdjsonLineFramer,
    OllamaChatConfig, OllamaChatProvider, OllamaError, OllamaReasoningEffort, OllamaThinkValue,
    PROVIDER_MODULE_ID, ParseContext, map_ollama_think, normalize_base_url,
    parse_ollama_ndjson_chunks, sanitize_schema_for_ollama,
};
use oms_sdk::{Provider, SdkError};
use oms_security_runtime::{
    BrokerSecretEntry, LiveEpochFence, ProtectedSecret, ScopedHttpCredentialBroker,
    StreamingLiteralRedactor, canonical_origin,
};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::mpsc,
};
use url::Url;

// ============================================================================
// Local Tokio HTTP/1.1 Test Server Utilities
// ============================================================================

#[derive(Debug, Clone)]
struct CapturedHttpRequest {
    request_line: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

async fn read_http_request(stream: &mut TcpStream) -> CapturedHttpRequest {
    let mut buf = Vec::with_capacity(4096);
    let header_end = loop {
        let mut tmp = [0u8; 1024];
        let n = stream.read(&mut tmp).await.expect("read HTTP request");
        if n == 0 {
            break buf.len();
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };

    let header_str = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = header_str.split("\r\n");
    let request_line = lines.next().unwrap_or("").to_owned();
    let mut headers = BTreeMap::new();
    let mut content_length = 0usize;

    for line in lines {
        if let Some((raw_name, raw_value)) = line.split_once(':') {
            let key = raw_name.trim().to_ascii_lowercase();
            let val = raw_value.trim().to_owned();
            if key == "content-length" {
                content_length = val.parse::<usize>().unwrap_or(0);
            }
            headers.insert(key, val);
        }
    }

    let already_read = buf.len().saturating_sub(header_end);
    let mut body = buf[header_end..].to_vec();
    if content_length > already_read {
        let mut rest = vec![0u8; content_length - already_read];
        stream
            .read_exact(&mut rest)
            .await
            .expect("read HTTP request body");
        body.extend_from_slice(&rest);
    }

    CapturedHttpRequest {
        request_line,
        headers,
        body,
    }
}

fn ndjson_body(records: &[Value]) -> String {
    let mut body = String::new();
    for record in records {
        body.push_str(&serde_json::to_string(record).unwrap());
        body.push('\n');
    }
    body
}

fn sample_read_file_tool() -> ToolDescriptor {
    ToolDescriptor {
        tool_id: "read_file".to_owned(),
        description: "Read a workspace file via brokered capability".to_owned(),
        input_schema_json: json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "path": { "type": ["string", "null"] }
            },
            "required": ["path"],
            "additionalProperties": false
        }),
        scheduling_class: SchedulingClass::Read,
        conflict_footprint: None,
        approval_severity: ApprovalSeverity::Low,
        speculation_class: SpeculationClass::None,
        mount_mode: MountMode::TopLevel,
        required_capabilities: Vec::new(),
    }
}

fn sample_list_dir_tool() -> ToolDescriptor {
    ToolDescriptor {
        tool_id: "list_dir".to_owned(),
        description: "List directory entries".to_owned(),
        input_schema_json: json!({
            "type": "object",
            "properties": { "dir": { "type": "string" } },
            "required": ["dir"],
            "additionalProperties": false
        }),
        scheduling_class: SchedulingClass::Read,
        conflict_footprint: None,
        approval_severity: ApprovalSeverity::Low,
        speculation_class: SpeculationClass::None,
        mount_mode: MountMode::TopLevel,
        required_capabilities: Vec::new(),
    }
}

fn mk_msg(
    entry_id: u64,
    parent_entry_id: Option<u64>,
    turn_id: u64,
    role: MessageRole,
    content: Vec<ContentBlock>,
) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id,
        turn_id: TurnId::new(turn_id),
        role,
        content,
        created_at_unix_ms: 1_750_000_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn mk_plan(
    turn_id: u64,
    model: &str,
    messages: Vec<CanonicalMessage>,
    tools: Vec<ToolDescriptor>,
) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::new(turn_id),
        attempt_id: AttemptId::initial(),
        model: model.to_owned(),
        messages,
        tools,
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-ollama-test").unwrap(),
        plan_digest: ContentDigest::sha256_of(format!("ollama-plan-{turn_id}").as_bytes()),
    }
}

async fn drain_events(mut rx: mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    let mut out = Vec::new();
    while let Some(ev) = rx.recv().await {
        out.push(ev);
    }
    out
}

// ============================================================================
// TEST 1: Live Tokio NDJSON Server (thinking + content + object & string tool_calls + Turn 2 replay)
// ============================================================================

#[tokio::test]
async fn test_1_live_tokio_ndjson_thinking_tools_usage_and_turn2_replay() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}/api");

    let captured_reqs = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
    let captured_srv = Arc::clone(&captured_reqs);

    let turn1_ndjson = ndjson_body(&[
        json!({"model":"qwen3:32b","message":{"role":"assistant","thinking":"Step 1: check files. ","content":""},"done":false}),
        json!({"model":"qwen3:32b","message":{"role":"assistant","thinking":"Step 2: invoke tools.","content":""},"done":false}),
        json!({"model":"qwen3:32b","message":{"role":"assistant","content":"Inspecting workspace now."},"done":false}),
        json!({
            "model":"qwen3:32b",
            "message":{
                "role":"assistant",
                "content":"",
                "tool_calls":[
                    {"type":"function","function":{"index":0,"name":"read_file","arguments":{"path":"Cargo.toml"}}},
                    {"type":"function","function":{"index":1,"name":"list_dir","arguments":"{\"dir\":\"src\"}"}}
                ]
            },
            "done":false
        }),
        json!({
            "model":"qwen3:32b",
            "message":{"role":"assistant","content":""},
            "done":true,
            "done_reason":"tool_calls",
            "prompt_eval_count":150,
            "prompt_eval_cached_count":40,
            "eval_count":35
        }),
    ]);

    let turn2_ndjson = ndjson_body(&[
        json!({"model":"qwen3:32b","message":{"role":"assistant","content":"Found oms-provider-ollama "},"done":false}),
        json!({"model":"qwen3:32b","message":{"role":"assistant","content":"with 6 source files."},"done":false}),
        json!({"model":"qwen3:32b","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop","prompt_eval_count":210,"prompt_eval_cached_count":140,"eval_count":12}),
    ]);

    let server_task = tokio::spawn(async move {
        for body in [turn1_ndjson, turn2_ndjson] {
            let (mut socket, _) = listener.accept().await.unwrap();
            let req = read_http_request(&mut socket).await;
            captured_srv.lock().unwrap().push(req);

            let head = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nConnection: close\r\n\r\n";
            socket.write_all(head.as_bytes()).await.unwrap();
            // Stream in tiny 5-byte chunks to exercise real partial-line TCP framing!
            for chunk in body.as_bytes().chunks(5) {
                socket.write_all(chunk).await.unwrap();
                socket.flush().await.unwrap();
            }
            let _ = socket.shutdown().await;
        }
    });

    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    let cfg = OllamaChatConfig::new(
        Some(&base_url),
        "qwen3:32b",
        ProviderAccountAffinity::new("acct-local-ollama").unwrap(),
    )
    .with_system_override("Be concise.")
    .with_reasoning_effort(OllamaReasoningEffort::High)
    .with_num_ctx(32_768)
    .with_temperature(0.2)
    .with_num_predict(4096);
    assert_eq!(cfg.endpoint_url, format!("http://{addr}/api/chat"));

    let cb_thinking = Arc::new(Mutex::new(String::new()));
    let cb_clone = Arc::clone(&cb_thinking);
    let provider = OllamaChatProvider::new(cfg, broker)
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(1_750_000_000_000)))
        .with_thinking_callback(Arc::new(move |delta: &str| {
            cb_clone.lock().unwrap().push_str(delta);
        }));
    assert_eq!(Provider::provider_id(&provider), PROVIDER_MODULE_ID);

    // Execute Turn 1 via oms_sdk::Provider trait!
    let turn1_msgs = vec![mk_msg(
        1,
        None,
        1,
        MessageRole::User,
        vec![ContentBlock::Text {
            text: "Inspect Cargo.toml and src".to_owned(),
        }],
    )];
    let tools = vec![sample_read_file_tool(), sample_list_dir_tool()];
    let plan1 = mk_plan(1, "qwen3:32b", turn1_msgs.clone(), tools.clone());

    let (tx1, rx1) = mpsc::channel(64);
    let res1 = Provider::stream_turn(&provider, plan1, tx1).await.unwrap();
    let events1 = drain_events(rx1).await;

    assert_eq!(res1.finish_reason, ProviderFinishReason::ToolCalls);
    assert_eq!(res1.usage.cached_input_tokens, 40);
    assert_eq!(res1.usage.input_tokens, 110); // 150 total - 40 cached
    assert_eq!(res1.usage.output_tokens, 35);
    assert_eq!(
        cb_thinking.lock().unwrap().as_str(),
        "Step 1: check files. Step 2: invoke tools."
    );
    assert_eq!(res1.tool_calls.len(), 2);
    assert_eq!(res1.tool_calls[0].tool_name, "read_file");
    assert_eq!(
        res1.tool_calls[0]
            .provider_call_id
            .as_ref()
            .map(oms_contracts::ProviderCallId::as_str),
        Some("ollama-call-0")
    );
    assert_eq!(
        res1.tool_calls[0].arguments_json,
        json!({"path": "Cargo.toml"})
    );
    assert_eq!(res1.tool_calls[1].tool_name, "list_dir");
    assert_eq!(
        res1.tool_calls[1]
            .provider_call_id
            .as_ref()
            .map(oms_contracts::ProviderCallId::as_str),
        Some("ollama-call-1")
    );
    assert_eq!(res1.tool_calls[1].arguments_json, json!({"dir": "src"}));
    assert_ne!(
        res1.tool_calls[0].logical_call_id,
        res1.tool_calls[1].logical_call_id
    );
    assert!(
        events1
            .iter()
            .any(|event| matches!(event, ProviderEvent::UsageUpdate(_)))
    );

    // Execute Turn 2 replaying assistant turn + role: "tool" results!
    let mut turn2_msgs = turn1_msgs;
    turn2_msgs.push(mk_msg(
        2,
        Some(1),
        1,
        MessageRole::Assistant,
        res1.assistant_content.clone(),
    ));
    turn2_msgs.push(mk_msg(
        3,
        Some(2),
        2,
        MessageRole::Tool,
        vec![
            ContentBlock::ToolResult(ToolResultBlock {
                logical_call_id: res1.tool_calls[0].logical_call_id,
                provider_call_id: res1.tool_calls[0].provider_call_id.clone(),
                provider_item_id: None,
                tool_name: "read_file".to_owned(),
                outcome: ToolOutcome::Completed {
                    output: ToolOutput::text("[package]\nname = \"oms-provider-ollama\""),
                },
            }),
            ContentBlock::ToolResult(ToolResultBlock {
                logical_call_id: res1.tool_calls[1].logical_call_id,
                provider_call_id: res1.tool_calls[1].provider_call_id.clone(),
                provider_item_id: None,
                tool_name: "list_dir".to_owned(),
                outcome: ToolOutcome::Completed {
                    output: ToolOutput::text(
                        "config.rs, encode.rs, error.rs, lib.rs, parse.rs, provider.rs",
                    ),
                },
            }),
        ],
    ));

    let plan2 = mk_plan(2, "qwen3:32b", turn2_msgs, tools);
    let constraints = Provider::projection_constraints(&provider, &plan2)
        .await
        .unwrap();
    assert_eq!(constraints.atomic_exchange_groups, vec![vec![2, 3]]);

    let (tx2, rx2) = mpsc::channel(64);
    let res2 = Provider::stream_turn(&provider, plan2, tx2).await.unwrap();
    let _events2 = drain_events(rx2).await;
    server_task.await.unwrap();

    assert_eq!(res2.finish_reason, ProviderFinishReason::Stop);
    assert_eq!(
        res2.assistant_content,
        vec![ContentBlock::Text {
            text: "Found oms-provider-ollama with 6 source files.".to_owned()
        }]
    );

    // Inspect captured wire requests!
    let reqs = captured_reqs.lock().unwrap();
    assert_eq!(reqs.len(), 2);
    assert!(reqs[0].request_line.starts_with("POST /api/chat "));
    assert!(!reqs[0].headers.contains_key("authorization"));

    let body1: Value = serde_json::from_slice(&reqs[0].body).unwrap();
    assert_eq!(body1["stream"], true);
    assert_eq!(body1["think"], "high");
    assert_eq!(body1["options"]["num_ctx"], 32_768);
    assert_eq!(body1["options"]["num_predict"], 4096);
    // Tool schema sanitized: `$schema` and boolean `additionalProperties` stripped, array `type` collapsed!
    let tool0_params = &body1["tools"][0]["function"]["parameters"];
    assert!(tool0_params.get("$schema").is_none());
    assert!(tool0_params.get("additionalProperties").is_none());
    assert_eq!(tool0_params["properties"]["path"]["type"], "string");

    // Turn 2 wire request carries assistant thinking + tool_calls + two `role: "tool"` messages!
    let body2: Value = serde_json::from_slice(&reqs[1].body).unwrap();
    let msgs2 = body2["messages"].as_array().unwrap();
    assert_eq!(msgs2[0]["role"], "system");
    assert_eq!(msgs2[1]["role"], "user");
    assert_eq!(msgs2[2]["role"], "assistant");
    assert_eq!(
        msgs2[2]["thinking"],
        "Step 1: check files. Step 2: invoke tools."
    );
    assert_eq!(msgs2[2]["tool_calls"].as_array().unwrap().len(), 2);
    assert_eq!(msgs2[3]["role"], "tool");
    assert_eq!(msgs2[3]["tool_name"], "read_file");
    assert_eq!(msgs2[4]["role"], "tool");
    assert_eq!(msgs2[4]["tool_name"], "list_dir");
}

// ============================================================================
// TEST 2: Inline `<think>...</think>` Fallback Splitter Across Split Chunks
// ============================================================================

#[tokio::test]
async fn test_2_inline_think_tag_fallback_splitter_and_callback() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");

    let ndjson = ndjson_body(&[
        json!({"message":{"role":"assistant","content":"<"},"done":false}),
        json!({"message":{"role":"assistant","content":"thi"},"done":false}),
        json!({"message":{"role":"assistant","content":"nk>Plan "},"done":false}),
        json!({"message":{"role":"assistant","content":"carefully</th"},"done":false}),
        json!({"message":{"role":"assistant","content":"ink>\nVisible "},"done":false}),
        json!({"message":{"role":"assistant","content":"answer."},"done":true,"done_reason":"stop","prompt_eval_count":10,"eval_count":5}),
    ]);

    let server_task = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let _ = read_http_request(&mut socket).await;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nConnection: close\r\n\r\n{ndjson}"
        );
        socket.write_all(resp.as_bytes()).await.unwrap();
        let _ = socket.shutdown().await;
    });

    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    let cfg = OllamaChatConfig::new(
        Some(&base_url),
        "deepseek-r1:14b",
        ProviderAccountAffinity::new("acct-inline-think").unwrap(),
    );
    let cb_buf = Arc::new(Mutex::new(String::new()));
    let cb_clone = Arc::clone(&cb_buf);
    let provider = OllamaChatProvider::new(cfg, broker)
        .unwrap()
        .with_thinking_callback(Arc::new(move |delta| {
            cb_clone.lock().unwrap().push_str(delta);
        }));

    let plan = mk_plan(
        1,
        "deepseek-r1:14b",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Think inline".to_owned(),
            }],
        )],
        Vec::new(),
    );

    let (tx, rx) = mpsc::channel(32);
    let res = provider.stream_turn_typed(plan, tx).await.unwrap();
    let events = drain_events(rx).await;
    server_task.await.unwrap();

    assert_eq!(cb_buf.lock().unwrap().as_str(), "Plan carefully");
    let visible: String = events
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::TextDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(visible, "Visible answer.");
    assert!(!visible.contains("<think>"));
    assert!(!visible.contains("</think>"));
    assert_eq!(res.assistant_content.len(), 2);
}

// ============================================================================
// TEST 3: `normalize_base_url`, `map_ollama_think`, and `sanitize_schema_for_ollama`
// ============================================================================

#[test]
fn test_3_normalize_base_url_map_ollama_think_and_sanitize_schema() {
    // normalize_base_url
    assert_eq!(normalize_base_url(None), "http://127.0.0.1:11434/api/chat");
    assert_eq!(
        normalize_base_url(Some("   ")),
        "http://127.0.0.1:11434/api/chat"
    );
    assert_eq!(
        normalize_base_url(Some("http://127.0.0.1:11434/")),
        "http://127.0.0.1:11434/api/chat"
    );
    assert_eq!(
        normalize_base_url(Some("http://127.0.0.1:11434/api")),
        "http://127.0.0.1:11434/api/chat"
    );
    assert_eq!(
        normalize_base_url(Some("http://127.0.0.1:11434/api/")),
        "http://127.0.0.1:11434/api/chat"
    );
    assert_eq!(
        normalize_base_url(Some("https://ollama.com")),
        "https://ollama.com/api/chat"
    );
    assert_eq!(
        normalize_base_url(Some("https://ollama.com/api/")),
        "https://ollama.com/api/chat"
    );

    // map_ollama_think
    assert_eq!(map_ollama_think(None, false), None);
    assert_eq!(
        map_ollama_think(Some(OllamaReasoningEffort::Off), false),
        Some(OllamaThinkValue::Bool(false))
    );
    assert_eq!(
        map_ollama_think(Some(OllamaReasoningEffort::Disabled), true),
        Some(OllamaThinkValue::Bool(false))
    );
    assert_eq!(
        map_ollama_think(Some(OllamaReasoningEffort::Minimal), false),
        Some(OllamaThinkValue::Level("low"))
    );
    assert_eq!(
        map_ollama_think(Some(OllamaReasoningEffort::Low), false),
        Some(OllamaThinkValue::Level("low"))
    );
    assert_eq!(
        map_ollama_think(Some(OllamaReasoningEffort::Medium), false),
        Some(OllamaThinkValue::Level("medium"))
    );
    assert_eq!(
        map_ollama_think(Some(OllamaReasoningEffort::High), false),
        Some(OllamaThinkValue::Level("high"))
    );
    assert_eq!(
        map_ollama_think(Some(OllamaReasoningEffort::XHigh), false),
        Some(OllamaThinkValue::Level("max"))
    );
    assert_eq!(
        map_ollama_think(Some(OllamaReasoningEffort::Max), false),
        Some(OllamaThinkValue::Level("max"))
    );
    assert_eq!(
        map_ollama_think(Some(OllamaReasoningEffort::High), true),
        Some(OllamaThinkValue::Bool(true))
    );

    // sanitize_schema_for_ollama
    let raw = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://example.com/tool.schema.json",
        "$comment": "draft 2020 metadata",
        "type": "object",
        "additionalProperties": false,
        "unevaluatedProperties": true,
        "properties": {
            "nullable_str": { "type": ["string", "null"] },
            "multi_type": { "type": ["string", "number"] },
            "open_list": { "type": "array", "items": true },
            "closed_not": { "not": false },
            "nested": {
                "type": "object",
                "additionalProperties": { "$schema": "draft", "type": ["boolean", "null"] }
            }
        }
    });
    let sanitized = sanitize_schema_for_ollama(&raw);
    assert!(sanitized.get("$schema").is_none());
    assert!(sanitized.get("$id").is_none());
    assert!(sanitized.get("$comment").is_none());
    assert!(sanitized.get("additionalProperties").is_none());
    assert!(sanitized.get("unevaluatedProperties").is_none());
    assert_eq!(sanitized["properties"]["nullable_str"]["type"], "string");
    assert_eq!(
        sanitized["properties"]["multi_type"]["allOf"][0]["anyOf"],
        json!([{"type": "string"}, {"type": "number"}])
    );
    assert!(sanitized["properties"]["open_list"]["items"]["anyOf"].is_array());
    assert!(sanitized["properties"]["closed_not"]["not"]["not"]["anyOf"].is_array());
    assert!(
        sanitized["properties"]["nested"]["additionalProperties"]
            .get("$schema")
            .is_none()
    );
    assert_eq!(
        sanitized["properties"]["nested"]["additionalProperties"]["type"],
        "boolean"
    );
}

// ============================================================================
// TEST 4: Top-Level Ollama `{"error": ...}` + B4 Duplicate Explicit Call IDs + Bad Args
// ============================================================================

#[tokio::test]
async fn test_4_top_level_error_and_b4_duplicate_call_ids_and_malformed_args() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");

    let err_ndjson = "{\"error\":\"model not found\"}\n";
    let dup_id_ndjson = concat!(
        "{\"message\":{\"role\":\"assistant\",\"tool_calls\":[",
        "{\"id\":\"call_dup_1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"}}},",
        "{\"id\":\"call_dup_1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":{\"path\":\"b.rs\"}}}",
        "]},\"done\":true,\"done_reason\":\"tool_calls\"}\n"
    );
    let empty_id_ndjson = concat!(
        "{\"message\":{\"role\":\"assistant\",\"tool_calls\":[",
        "{\"id\":\"   \",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"}}}",
        "]},\"done\":true,\"done_reason\":\"tool_calls\"}\n"
    );
    let bad_args_ndjson = concat!(
        "{\"message\":{\"role\":\"assistant\",\"tool_calls\":[",
        "{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{BROKEN_JSON\"}}",
        "]},\"done\":true,\"done_reason\":\"tool_calls\"}\n"
    );

    let server_task = tokio::spawn(async move {
        for body in [err_ndjson, dup_id_ndjson, empty_id_ndjson, bad_args_ndjson] {
            let (mut socket, _) = listener.accept().await.unwrap();
            let _ = read_http_request(&mut socket).await;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nConnection: close\r\n\r\n{body}"
            );
            socket.write_all(resp.as_bytes()).await.unwrap();
            let _ = socket.shutdown().await;
        }
    });

    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    let cfg = OllamaChatConfig::new(
        Some(&base_url),
        "qwen3:32b",
        ProviderAccountAffinity::new("acct-b4").unwrap(),
    );
    let provider = OllamaChatProvider::new(cfg, broker).unwrap();
    let plan = mk_plan(
        1,
        "qwen3:32b",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "run".to_owned(),
            }],
        )],
        vec![sample_read_file_tool()],
    );

    // 4A: Top-level Ollama error record surfaces typed ProviderStreamError
    let (tx_err, _rx_err) = mpsc::channel(16);
    let err_model = provider
        .stream_turn_typed(plan.clone(), tx_err)
        .await
        .expect_err("top-level Ollama error must fail");
    assert!(matches!(
        err_model,
        OllamaError::ProviderStreamError { ref message } if message == "model not found"
    ));

    // 4B: Duplicate explicit call IDs fail closed (B4) with distinct LogicalCallIds & ZERO ToolCallProposed!
    let (tx_dup, rx_dup) = mpsc::channel(32);
    let err_dup = provider
        .stream_turn_typed(plan.clone(), tx_dup)
        .await
        .expect_err("duplicate explicit call ID must fail closed");
    let ev_dup = drain_events(rx_dup).await;
    match err_dup {
        OllamaError::MalformedNativeCorrelation {
            kind,
            logical_call_ids,
            native_call_id,
            ..
        } => {
            assert_eq!(kind, MalformedCorrelationKind::DuplicateCallId);
            assert_eq!(native_call_id.as_deref(), Some("call_dup_1"));
            assert_eq!(logical_call_ids.len(), 2);
            assert_ne!(logical_call_ids[0], logical_call_ids[1]);
        }
        other => panic!("expected MalformedNativeCorrelation(DuplicateCallId), got {other:?}"),
    }
    assert!(!ev_dup.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));

    // 4C: Empty explicit call ID fails closed (B4)
    let (tx_empty, rx_empty) = mpsc::channel(32);
    let err_empty = provider
        .stream_turn_typed(plan.clone(), tx_empty)
        .await
        .expect_err("empty explicit call ID must fail closed");
    let ev_empty = drain_events(rx_empty).await;
    assert!(matches!(
        err_empty,
        OllamaError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::EmptyExplicitCallId,
            ..
        }
    ));
    assert!(!ev_empty.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));

    // 4D: Malformed stringified JSON arguments fail closed
    let (tx_bad, rx_bad) = mpsc::channel(32);
    let err_bad = provider
        .stream_turn_typed(plan, tx_bad)
        .await
        .expect_err("malformed tool arguments must fail closed");
    let ev_bad = drain_events(rx_bad).await;
    assert!(matches!(err_bad, OllamaError::MalformedResponse(_)));
    assert!(!ev_bad.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));

    server_task.await.unwrap();
}

/// Run one turn against a server that answers with `status_line` and `body`, and return its error.
async fn turn_error(status_line: &str, body: &str) -> OllamaError {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let resp = format!(
        "HTTP/1.1 {status_line}\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let server_task = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let _ = read_http_request(&mut socket).await;
        socket.write_all(resp.as_bytes()).await.unwrap();
        let _ = socket.shutdown().await;
    });

    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    let cfg = OllamaChatConfig::new(
        Some(&base_url),
        "qwen3:32b",
        ProviderAccountAffinity::new("acct-scrub").unwrap(),
    );
    let provider = OllamaChatProvider::new(cfg, broker).unwrap();
    let plan = mk_plan(
        1,
        "qwen3:32b",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "run".to_owned(),
            }],
        )],
        Vec::new(),
    );
    let (tx, _rx) = mpsc::channel(16);
    let err = provider
        .stream_turn_typed(plan, tx)
        .await
        .expect_err("the turn must fail");
    server_task.await.unwrap();
    err
}

#[tokio::test]
async fn test_4b_upstream_error_text_is_scrubbed_and_bounded() {
    // JSON error message.
    let err = turn_error(
        "401 Unauthorized",
        "{\"error\":\"Incorrect API key provided: sk-supersecret987. Check it.\"}",
    )
    .await;
    assert_eq!(
        err,
        OllamaError::HttpStatus {
            status: 401,
            body_excerpt: "Incorrect API key provided: [REDACTED]. Check it.".to_owned(),
        }
    );

    // Raw body.
    let err = turn_error(
        "403 Forbidden",
        "rejected Authorization: Bearer opaque_tok_1, x-api-key: opaque_tok_2, api_key=opaque_tok_3&mode=fast",
    )
    .await;
    assert_eq!(
        err,
        OllamaError::HttpStatus {
            status: 403,
            body_excerpt: "rejected Authorization: Bearer [REDACTED], x-api-key: [REDACTED], api_key=[REDACTED]&mode=fast"
                .to_owned(),
        }
    );

    // A key across the 512-byte limit, with and without a recognizable pattern. No part may remain.
    let pad = "x ".repeat(250);
    for key in [
        "sk-crossing-the-limit-secret",
        "opaquecrossingthelimitsecretvalue",
    ] {
        let body = json!({ "error": format!("{pad}{key} tail") }).to_string();
        let err = turn_error("401 Unauthorized", &body).await;
        let OllamaError::HttpStatus { body_excerpt, .. } = err else {
            panic!("expected HttpStatus, got {err:?}");
        };
        assert!(!body_excerpt.contains("sk-"), "{body_excerpt}");
        assert!(!body_excerpt.contains("opaque"), "{body_excerpt}");
        assert!(body_excerpt.ends_with("..."), "{body_excerpt}");
        assert!(body_excerpt.len() <= 515);
    }

    // In-band errors, as a string and as an object.
    let long_tail = "y ".repeat(600);
    for error in [
        json!(format!("bad key sk-inband-secret {long_tail}")),
        json!({ "message": format!("bad key sk-inband-secret {long_tail}") }),
    ] {
        let err = turn_error("200 OK", &format!("{}\n", json!({ "error": error }))).await;
        let OllamaError::ProviderStreamError { message } = err else {
            panic!("expected ProviderStreamError, got {err:?}");
        };
        assert!(message.contains("bad key [REDACTED]"), "{message}");
        assert!(message.len() <= 515);
    }

    // A malformed record echoed into the error.
    let record = json!({
        "message": { "role": "assistant", "tool_calls": [
            { "function": { "name": "read_file", "arguments": ["Bearer echoed_tok"] } }
        ]},
        "done": true
    });
    let err = turn_error("200 OK", &format!("{record}\n")).await;
    assert!(matches!(err, OllamaError::MalformedResponse(_)));
    assert!(!err.to_string().contains("echoed_tok"), "{err}");
}

// ============================================================================
// TEST 5 (B5): Cross-Origin HTTP 302 Redirect Rejected Fail-Closed & Brokered Bearer Auth
// ============================================================================

#[tokio::test]
async fn test_5_b5_cross_origin_302_redirect_rejected_and_brokered_bearer_auth() {
    let canary_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let canary_addr = canary_listener.local_addr().unwrap();
    let canary_hits = Arc::new(AtomicUsize::new(0));
    let canary_hits_srv = Arc::clone(&canary_hits);

    let _canary_task = tokio::spawn(async move {
        while let Ok((mut sock, _)) = canary_listener.accept().await {
            canary_hits_srv.fetch_add(1, Ordering::SeqCst);
            let _ = sock.shutdown().await;
        }
    });

    let origin_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin_addr = origin_listener.local_addr().unwrap();
    let origin_base = format!("http://{origin_addr}");
    let origin_endpoint = format!("http://{origin_addr}/api/chat");
    let cross_origin_target = format!("http://{canary_addr}/steal-ollama-token");

    let captured_auth_header = Arc::new(Mutex::new(None::<String>));
    let captured_auth_srv = Arc::clone(&captured_auth_header);

    let origin_task = tokio::spawn(async move {
        // Request 1: 302 Redirect -> MUST be rejected fail-closed!
        {
            let (mut socket, _) = origin_listener.accept().await.unwrap();
            let _ = read_http_request(&mut socket).await;
            let resp = format!(
                "HTTP/1.1 302 Found\r\nLocation: {cross_origin_target}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            socket.write_all(resp.as_bytes()).await.unwrap();
            let _ = socket.shutdown().await;
        }
        // Request 2: 200 OK -> verify broker injected Bearer token at transport boundary!
        {
            let (mut socket, _) = origin_listener.accept().await.unwrap();
            let req = read_http_request(&mut socket).await;
            *captured_auth_srv.lock().unwrap() = req.headers.get("authorization").cloned();
            let body = "{\"message\":{\"role\":\"assistant\",\"content\":\"Cloud OK\"},\"done\":true,\"done_reason\":\"stop\"}\n";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nConnection: close\r\n\r\n{body}"
            );
            socket.write_all(resp.as_bytes()).await.unwrap();
            let _ = socket.shutdown().await;
        }
    });

    let raw_bearer = "ollama-cloud-secret-token-never-exfiltrate-554433";
    let handle = SecretHandleId::new("ollama-api-key").unwrap();
    let parsed = Url::parse(&origin_endpoint).unwrap();
    let origin = canonical_origin(&parsed).unwrap();

    let redactor = StreamingLiteralRedactor::with_default_limit(vec![ProtectedSecret::new(
        "ollama-api-key",
        raw_bearer.as_bytes().to_vec(),
        b"[REDACTED]".to_vec(),
    )])
    .unwrap();
    let broker = Arc::new(
        ScopedHttpCredentialBroker::new(LiveEpochFence::initial())
            .unwrap()
            .with_redactor(redactor),
    );
    broker
        .register_secret(
            BrokerSecretEntry::new(
                handle.clone(),
                raw_bearer,
                vec![origin],
                vec!["/api/chat".to_owned()],
            )
            .unwrap(),
        )
        .unwrap();

    let cfg = OllamaChatConfig::new(
        Some(&origin_base),
        "qwen3:32b",
        ProviderAccountAffinity::new("acct-ollama-cloud").unwrap(),
    )
    .with_secret_handle(handle);
    assert_eq!(cfg.redirect_policy, RedirectPolicy::DenyAll);
    assert!(!format!("{cfg:?} {broker:?}").contains(raw_bearer));

    let provider = OllamaChatProvider::new(cfg, broker).unwrap();
    let plan = mk_plan(
        1,
        "qwen3:32b",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "ping".to_owned(),
            }],
        )],
        Vec::new(),
    );

    // 5A: HTTP 302 rejected fail-closed with zero credential leakage!
    let (tx1, _rx1) = mpsc::channel(16);
    let err = provider
        .stream_turn_typed(plan.clone(), tx1)
        .await
        .expect_err("HTTP 302 MUST fail closed");
    assert!(matches!(
        err,
        OllamaError::Broker(SdkError::CapabilityDenied(_))
    ));
    assert!(!format!("{err:?} {err}").contains(raw_bearer));
    assert_eq!(
        canary_hits.load(Ordering::SeqCst),
        0,
        "canary redirect target MUST receive zero requests"
    );

    // 5B: Authorized 200 OK carries broker-injected Bearer token!
    let (tx2, _rx2) = mpsc::channel(16);
    let ok = provider.stream_turn_typed(plan, tx2).await.unwrap();
    assert_eq!(ok.finish_reason, ProviderFinishReason::Stop);
    origin_task.await.unwrap();
    assert_eq!(
        captured_auth_header.lock().unwrap().as_deref(),
        Some("Bearer ollama-cloud-secret-token-never-exfiltrate-554433")
    );
}

// ============================================================================
// TEST 6: Multi-Byte UTF-8 Emoji/CJK Split Across 1-Byte Chunks & Line Cap OOM Guard
// ============================================================================

#[tokio::test]
async fn test_6_utf8_multibyte_emoji_cjk_1byte_splits_and_line_cap() {
    let thinking_utf8 = "思考中: 日本語テスト 🦀🔥";
    let content_utf8 = "こんにちは世界！中文测试 🚀✨ café";

    let raw_ndjson = format!(
        "{}\n{}\n{}\n",
        serde_json::to_string(&json!({
            "message": { "role": "assistant", "thinking": thinking_utf8, "content": "" },
            "done": false
        }))
        .unwrap(),
        serde_json::to_string(&json!({
            "message": { "role": "assistant", "content": content_utf8 },
            "done": false
        }))
        .unwrap(),
        serde_json::to_string(&json!({
            "message": { "role": "assistant", "content": "" },
            "done": true,
            "done_reason": "stop",
            "prompt_eval_count": 20,
            "eval_count": 15
        }))
        .unwrap(),
    );

    // Split into 1-byte slices — EVERY 3-byte CJK char and 4-byte emoji is torn across chunk boundaries!
    let single_byte_chunks: Vec<&[u8]> = raw_ndjson.as_bytes().chunks(1).collect();

    let cfg = OllamaChatConfig::new(
        None,
        "qwen3:32b",
        ProviderAccountAffinity::new("acct-utf8").unwrap(),
    );
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"utf8-test"),
        compatibility_key: cfg.compatibility_key(),
        now_unix_ms: 1_750_000_000_000,
        max_line_bytes: 64 * 1024,
    };
    let alloc = LogicalCallIdAllocator::default();
    let (tx, rx) = mpsc::channel(32);

    let result = parse_ollama_ndjson_chunks(single_byte_chunks, &ctx, &alloc, None, &tx)
        .await
        .expect("1-byte split multi-byte UTF-8 NDJSON must parse cleanly");
    drop(tx);
    let events = drain_events(rx).await;
    assert!(
        events.iter().any(
            |event| matches!(event, ProviderEvent::TextDelta { delta } if delta == content_utf8)
        )
    );
    assert!(events.iter().any(
        |event| matches!(event, ProviderEvent::ReasoningDelta { delta } if delta == thinking_utf8)
    ));

    assert_eq!(
        result.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: thinking_utf8.to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: content_utf8.to_owned(),
            },
        ]
    );

    // Strict max_line_bytes OOM guard fails closed before buffering unbounded input!
    let mut framer = NdjsonLineFramer::new(32);
    let err = framer
        .push(b"{\"message\":{\"content\":\"this line definitely exceeds thirty two bytes\"}}")
        .expect_err("oversized NDJSON line MUST fail closed");
    assert_eq!(err, OllamaError::LineLimitExceeded { max_bytes: 32 });
}

// ============================================================================
// TEST 7: `oms-module.toml` Contract Manifest Validation
// ============================================================================

#[test]
fn test_7_oms_module_toml_contract_validation() {
    let manifest_toml = include_str!("../oms-module.toml");
    let manifest = ModuleManifest::from_toml_str(manifest_toml)
        .expect("oms-module.toml must parse and pass ModuleManifest::validate");

    assert_eq!(manifest.module_id.as_str(), PROVIDER_MODULE_ID);
    assert_eq!(manifest.transport, ModuleTransport::StaticRust);
    assert_eq!(manifest.trust_class, TrustClass::TrustedStatic);
    assert_eq!(manifest.interfaces.len(), 1);

    let iface = &manifest.interfaces[0];
    assert_eq!(iface.slot, ContractSlot::Provider);
    assert!(
        iface
            .negotiated_features
            .iter()
            .any(|feature| feature == "streaming_ndjson")
    );
    assert!(
        iface
            .negotiated_features
            .iter()
            .any(|feature| feature == "schema_sanitization")
    );
    assert!(
        iface
            .negotiated_features
            .iter()
            .any(|feature| feature == "brokered_optional_bearer")
    );

    assert!(iface.capabilities.iter().any(|cap| matches!(
        cap,
        CapabilitySpec::NetworkConnect {
            origin,
            protocol: NetworkProtocol::Http,
            redirect_policy: RedirectPolicy::DenyAll,
        } if origin == "http://127.0.0.1:11434"
    )));
    assert!(iface.capabilities.iter().any(|cap| matches!(
        cap,
        CapabilitySpec::NetworkConnect {
            origin,
            protocol: NetworkProtocol::Https,
            redirect_policy: RedirectPolicy::DenyAll,
        } if origin == "https://ollama.com"
    )));
    assert!(iface.capabilities.iter().any(|cap| matches!(
        cap,
        CapabilitySpec::SecretUse {
            secret_handle,
            operation,
            ..
        } if secret_handle.as_str() == "ollama-api-key" && operation == "http_bearer_auth"
    )));
}
