//! Prompt regions, call order and streaming of `oms-provider-ollama` (RFC-0001 §4.4 Slots 1 and 2).

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_contracts::{
    ArtifactDigest, AttemptId, AuthorizationDomain, BlobRef, BranchId, CanonicalMessage,
    ContentBlock, ContentDigest, DeliveryState, ExecutionContextScope, ExecutionOwner,
    HttpBrokerRequest, HttpBrokerResponse, InjectionReceipt, LogicalCallId, MessageRole,
    PromptRegion, ProviderAccountAffinity, ProviderCallId, ProviderEvent, ProviderRequestPlan,
    ProviderTurnResult, RunId, SessionId, ToolCallSpec, ToolOutcome, ToolOutput, ToolResultBlock,
    TurnId,
};
use oms_provider_ollama::{
    EncodeOptions, FixedClock, OllamaChatConfig, OllamaChatProvider, OllamaCorrelationPayload,
    OllamaError, encode_ollama_chat_request, encode_ollama_chat_request_with_options, model_family,
    normalize_base_url,
};
use oms_provider_support::{InMemoryReplayPayloadStore, ReplayPayloadStore};
use oms_sdk::{
    HttpBrokerStreamResponse, HttpCredentialBroker, InMemoryContributionResolver, SdkError,
};
use serde_json::{Value, json};
use tokio::sync::mpsc;

type Chunks = mpsc::Receiver<Result<Vec<u8>, SdkError>>;

/// Broker that answers the requests in order.
#[derive(Default)]
struct ScriptedBroker {
    responses: Mutex<VecDeque<(u16, Chunks)>>,
}

impl ScriptedBroker {
    fn respond(&self, status: u16, chunks: &[&[u8]]) {
        let (sender, receiver) = mpsc::channel(chunks.len().max(1));
        for chunk in chunks {
            sender.try_send(Ok(chunk.to_vec())).unwrap();
        }
        self.respond_live(status, receiver);
    }

    fn respond_live(&self, status: u16, chunks: Chunks) {
        self.responses.lock().unwrap().push_back((status, chunks));
    }
}

#[async_trait]
impl HttpCredentialBroker for ScriptedBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal("the reply must be streamed".to_owned()))
    }

    async fn execute_http_stream(
        &self,
        req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        let (status, chunks) = self.responses.lock().unwrap().pop_front().unwrap();
        Ok(HttpBrokerStreamResponse {
            status,
            headers: BTreeMap::new(),
            final_url: req.url,
            redirect_count: 0,
            chunks,
        })
    }
}

fn message(entry_id: u64, role: MessageRole, content: Vec<ContentBlock>) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: entry_id.checked_sub(1).filter(|parent| *parent > 0),
        turn_id: TurnId::new(entry_id),
        role,
        content,
        created_at_unix_ms: 1,
        injection_receipts: Vec::new(),
    }
}

fn text(text: &str) -> ContentBlock {
    ContentBlock::Text {
        text: text.to_owned(),
    }
}

fn plan(turn_id: u64, messages: Vec<CanonicalMessage>) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::new(1),
        branch_id: BranchId::new(1),
        run_id: RunId::new(1),
        turn_id: TurnId::new(turn_id),
        attempt_id: AttemptId::new(1),
        model: String::new(),
        messages,
        tools: Vec::new(),
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain").unwrap(),
        plan_digest: ContentDigest::sha256_of(b"plan"),
    }
}

fn receipt(id: &str, placement: PromptRegion, state: DeliveryState) -> InjectionReceipt {
    InjectionReceipt {
        injection_id: id.to_owned(),
        module_digest: ArtifactDigest::sha256_of(b"module"),
        config_digest: ContentDigest::sha256_of(b"config"),
        renderer_version: semver::Version::new(1, 0, 0),
        placement,
        ordering_key: id.to_owned(),
        rendered_content_ref: BlobRef::new(format!("blob:{id}")).unwrap(),
        rendered_content_digest: ContentDigest::sha256_of(id.as_bytes()),
        visibility_scope: ExecutionContextScope::UserGlobal,
        delivery_state: state,
        delivered_at_unix_ms: None,
    }
}

/// Resolver whose text for each receipt is the ID of the receipt.
fn resolver(receipts: &[InjectionReceipt]) -> Arc<InMemoryContributionResolver> {
    let mut resolver = InMemoryContributionResolver::new();
    for receipt in receipts {
        resolver.insert(
            receipt.rendered_content_ref.clone(),
            receipt.injection_id.as_str(),
        );
    }
    Arc::new(resolver)
}

/// One receipt per region, from the last region to the first.
fn receipts_of_every_region() -> Vec<InjectionReceipt> {
    [
        ("compaction", PromptRegion::CompactionEpoch),
        ("tail", PromptRegion::VolatileTail),
        ("recall", PromptRegion::TurnLocalRecall),
        ("history", PromptRegion::HistoricalExchanges),
        ("memory", PromptRegion::SessionStartMemory),
        ("tools", PromptRegion::ToolDefs),
        ("rules", PromptRegion::SystemInstructions),
    ]
    .into_iter()
    .map(|(id, region)| receipt(id, region, DeliveryState::Frozen))
    .collect()
}

/// Take the events that arrived. The time of the acknowledgement is set to 0, because it differs
/// between runs.
fn drain(receiver: &mut mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    std::iter::from_fn(|| receiver.try_recv().ok())
        .map(|event| match event {
            ProviderEvent::RequestAcknowledged { response_id, .. } => {
                ProviderEvent::RequestAcknowledged {
                    response_id,
                    acknowledged_at_unix_ms: 0,
                }
            }
            event => event,
        })
        .collect()
}

fn tool_call(number: u64, native_id: Option<&str>) -> ContentBlock {
    ContentBlock::ToolCall(ToolCallSpec {
        logical_call_id: LogicalCallId::new(number),
        provider_call_id: native_id.map(|id| ProviderCallId::new(id).unwrap()),
        provider_item_id: None,
        execution_owner: ExecutionOwner::Host,
        tool_name: format!("tool_{number}"),
        arguments_json: json!({}),
    })
}

fn tool_result(number: u64, native_id: Option<&str>) -> ContentBlock {
    ContentBlock::ToolResult(ToolResultBlock {
        logical_call_id: LogicalCallId::new(number),
        provider_call_id: native_id.map(|id| ProviderCallId::new(id).unwrap()),
        provider_item_id: None,
        tool_name: format!("tool_{number}"),
        outcome: ToolOutcome::Completed {
            output: ToolOutput::text(format!("result {number}")),
        },
    })
}

const FIRST_TEXT_END: &str = "東京🦀\"}}\n";
const REPLY: &str = concat!(
    "{\"message\":{\"content\":\"東京🦀\"}}\n",
    "{\"message\":{\"tool_calls\":[{\"function\":{\"name\":\"read\",\"arguments\":{}}}]}}\r\n",
    "{\"message\":{\"content\":\"\"},\"done\":true,\"done_reason\":\"stop\"}",
);

fn config(model: &str) -> OllamaChatConfig {
    OllamaChatConfig::new(
        None,
        model,
        ProviderAccountAffinity::new("account").unwrap(),
    )
}

fn provider(broker: &Arc<ScriptedBroker>) -> OllamaChatProvider {
    let broker: Arc<dyn HttpCredentialBroker> = Arc::clone(broker) as _;
    OllamaChatProvider::new(config("qwen3:32b"), broker)
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(1)))
}

#[test]
fn every_region_is_sent_in_planner_order_and_only_instructions_as_system() {
    let mut request = plan(1, vec![message(1, MessageRole::User, vec![text("hi")])]);
    request.rendered_contributions = receipts_of_every_region();
    let config = config("qwen3:32b").with_system_override("base");
    assert!(matches!(
        encode_ollama_chat_request(&config, &request),
        Err(OllamaError::UnresolvedContribution(_))
    ));

    let resolver = resolver(&request.rendered_contributions);
    let options = EncodeOptions::new().with_contribution_resolver(resolver.as_ref());
    let encoded = encode_ollama_chat_request_with_options(&config, &request, &options).unwrap();
    let messages = encoded.body["messages"].as_array().unwrap();
    let sent: Vec<(&str, &str)> = messages
        .iter()
        .map(|item| {
            (
                item["role"].as_str().unwrap(),
                item["content"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        sent,
        [
            ("system", "base"),
            ("system", "rules"),
            ("user", "tools"),
            ("user", "memory"),
            ("user", "history"),
            ("user", "compaction"),
            ("user", "recall"),
            ("user", "tail"),
            ("user", "hi"),
        ]
    );
}

#[tokio::test]
async fn a_call_without_an_id_stays_without_one() {
    let broker = Arc::new(ScriptedBroker::default());
    broker.respond(200, &[REPLY.as_bytes()]);
    let store = Arc::new(InMemoryReplayPayloadStore::new());
    let (events, _received) = mpsc::channel(32);
    let request = plan(1, vec![message(1, MessageRole::User, vec![text("hi")])]);
    let turn = provider(&broker)
        .with_replay_store(Arc::clone(&store) as Arc<dyn ReplayPayloadStore>)
        .stream_turn_typed(request, events)
        .await
        .unwrap();
    assert_eq!(turn.tool_calls[0].provider_call_id, None);

    let bytes = store
        .load_bytes(&turn.replay_attachments[0].payload_ref)
        .unwrap();
    let payload: OllamaCorrelationPayload = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(payload.correlations[0].provider_call_id, None);
    assert_eq!(
        payload.correlations[0].logical_call_id,
        turn.tool_calls[0].logical_call_id
    );
}

#[test]
fn tool_results_follow_the_order_of_their_calls() {
    let request = plan(
        5,
        vec![
            message(1, MessageRole::User, vec![text("hi")]),
            message(
                2,
                MessageRole::Assistant,
                vec![tool_call(1, None), tool_call(2, None), tool_call(3, None)],
            ),
            message(3, MessageRole::Tool, vec![tool_result(3, None)]),
            message(
                4,
                MessageRole::Tool,
                vec![tool_result(2, None), tool_result(1, None)],
            ),
            message(5, MessageRole::User, vec![text("next")]),
        ],
    );
    let encoded = encode_ollama_chat_request(&config("qwen3:32b"), &request).unwrap();
    let messages = encoded.body["messages"].as_array().unwrap();
    let results: Vec<&Value> = messages[2..5].iter().map(|item| &item["content"]).collect();
    assert_eq!(results, ["result 1", "result 2", "result 3"]);
    assert_eq!(messages[5]["content"], "next");
    assert_eq!(encoded.covered_entries, [1, 2, 3, 4, 5]);
}

#[test]
fn the_compatibility_key_names_the_model_family() {
    let config = config("qwen3:32b");
    let key = |model: &str| config.compatibility_key_for_model(model);
    assert_eq!(key("qwen3:32b"), key("qwen3:8b"));
    assert_ne!(key("qwen3:32b"), key("llama3.3:70b"));
    assert_eq!(
        model_family("localhost:5000/Team/model"),
        "localhost:5000/team/model"
    );
}

#[tokio::test]
async fn text_arrives_before_the_reply_is_complete() {
    let broker = Arc::new(ScriptedBroker::default());
    let (chunks, receiver) = mpsc::channel(4);
    broker.respond_live(200, receiver);
    let provider = provider(&broker);
    let (events, mut event_stream) = mpsc::channel(32);
    let request = plan(1, vec![message(1, MessageRole::User, vec![text("hi")])]);
    let turn = tokio::spawn(async move { provider.stream_turn_typed(request, events).await });

    let (first, rest) = REPLY.split_at(REPLY.find(FIRST_TEXT_END).unwrap() + FIRST_TEXT_END.len());
    chunks.send(Ok(first.as_bytes().to_vec())).await.unwrap();
    loop {
        let event = event_stream
            .recv()
            .await
            .expect("the text comes before the end");
        if matches!(event, ProviderEvent::TextDelta { .. }) {
            break;
        }
    }

    chunks.send(Ok(rest.as_bytes().to_vec())).await.unwrap();
    drop(chunks);
    turn.await.unwrap().unwrap();
}

#[tokio::test]
async fn the_reply_does_not_depend_on_where_the_chunks_end() {
    let mut expected = None;
    for position in 0..=REPLY.len() {
        let (start, end) = REPLY.as_bytes().split_at(position);
        let broker = Arc::new(ScriptedBroker::default());
        broker.respond(200, &[start, end]);
        let (events, mut received) = mpsc::channel(64);
        let request = plan(1, vec![message(1, MessageRole::User, vec![text("hi")])]);
        let turn = provider(&broker)
            .stream_turn_typed(request, events)
            .await
            .unwrap();
        let reply = (turn, drain(&mut received));
        assert_eq!(
            *expected.get_or_insert_with(|| reply.clone()),
            reply,
            "{position}"
        );
    }
    let (turn, _) = expected.unwrap();
    assert_eq!(turn.tool_calls.len(), 1);
    assert!(turn.assistant_content.contains(&text("東京🦀")));
}

#[tokio::test]
async fn a_broken_transfer_is_an_error() {
    let broker = Arc::new(ScriptedBroker::default());
    let (chunks, receiver) = mpsc::channel(1);
    chunks
        .try_send(Err(SdkError::Internal("connection reset".to_owned())))
        .unwrap();
    broker.respond_live(200, receiver);
    let (events, _received) = mpsc::channel(8);
    let request = plan(1, vec![message(1, MessageRole::User, vec![text("hi")])]);
    let error = provider(&broker)
        .stream_turn_typed(request, events)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("connection reset"), "{error}");
}

/// The contents of a request with a finished run before the last question, and `recall` for it.
fn contents_with(recall: &str) -> Vec<Value> {
    let mut request = plan(
        3,
        vec![
            message(1, MessageRole::User, vec![text("old question")]),
            message(2, MessageRole::Assistant, vec![text("old answer")]),
            message(3, MessageRole::User, vec![text("question")]),
        ],
    );
    request.rendered_contributions = vec![
        receipt(recall, PromptRegion::TurnLocalRecall, DeliveryState::Frozen),
        receipt(
            "memory",
            PromptRegion::SessionStartMemory,
            DeliveryState::Frozen,
        ),
    ];
    let resolver = resolver(&request.rendered_contributions);
    let options = EncodeOptions::new().with_contribution_resolver(resolver.as_ref());
    let encoded =
        encode_ollama_chat_request_with_options(&config("qwen3:32b"), &request, &options).unwrap();
    encoded.body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["content"].clone())
        .collect()
}

#[test]
fn a_new_recall_leaves_the_older_history_unchanged() {
    assert_eq!(
        contents_with("recall-1"),
        [
            "memory",
            "old question",
            "old answer",
            "recall-1",
            "question"
        ]
    );
    assert_eq!(
        contents_with("recall-1")[..3],
        contents_with("recall-2")[..3]
    );
}

/// Run one turn whose reply is `records` and then the end of the connection.
async fn run_records(records: &[Value]) -> Result<ProviderTurnResult, OllamaError> {
    let broker = Arc::new(ScriptedBroker::default());
    let lines: Vec<String> = records.iter().map(|record| format!("{record}\n")).collect();
    let chunks: Vec<&[u8]> = lines.iter().map(String::as_bytes).collect();
    broker.respond(200, &chunks);
    let (events, _received) = mpsc::channel(32);
    let request = plan(1, vec![message(1, MessageRole::User, vec![text("hi")])]);
    provider(&broker).stream_turn_typed(request, events).await
}

#[tokio::test]
async fn a_stream_that_ends_too_early_is_an_error() {
    let partial = json!({"message": {"role": "assistant", "content": "Hel"}, "done": false});
    let error = run_records(std::slice::from_ref(&partial))
        .await
        .unwrap_err();
    assert!(error.to_string().contains("ended before"), "{error}");

    let result = run_records(&[partial, json!({"done": true})]).await;
    assert_eq!(result.unwrap().assistant_content, [text("Hel")]);
}

#[tokio::test]
async fn a_null_error_is_not_an_error() {
    let record = json!({
        "error": null, "message": {"role": "assistant", "content": "Hello"}, "done": true
    });
    let result = run_records(&[record]).await;
    assert_eq!(result.unwrap().assistant_content, [text("Hello")]);
}

#[test]
fn an_endpoint_error_does_not_show_the_endpoint() {
    let config = OllamaChatConfig::new(
        Some("https://user:hunter/2@example.com"),
        "qwen3:32b",
        ProviderAccountAffinity::new("account").unwrap(),
    );
    let message = config.validate().unwrap_err().to_string();
    assert!(message.contains("invalid Ollama endpoint_url"), "{message}");
    assert!(!message.contains("hunter"), "{message}");
}

#[test]
fn hostless_scheme_urls_are_not_rewritten_into_api_host_and_fail_validation() {
    let affinity = ProviderAccountAffinity::new("account").unwrap();

    // Positive controls: valid hosts (including a literal `api` hostname) normalize and validate.
    for (raw, expected) in [
        ("https://api", "https://api/api/chat"),
        (
            "https://ollama.example.com/proxy/api/",
            "https://ollama.example.com/proxy/api/chat",
        ),
        (
            "http://[::1]:11434/api/chat/",
            "http://[::1]:11434/api/chat",
        ),
    ] {
        assert_eq!(normalize_base_url(Some(raw)), expected, "{raw}");
        let cfg = OllamaChatConfig::new(Some(raw), "qwen3:32b", affinity.clone());
        assert_eq!(cfg.endpoint_url, expected, "{raw}");
        cfg.validate().expect("valid base URL must pass validation");
    }

    // Hostless or malformed authority URLs must stay unmodified and fail validation.
    for raw in [
        "https://",
        "http://",
        "https:///",
        "https:///api",
        "https:///api/",
        "https:///api/chat",
        "https:/api",
        "https:/api/chat",
        "https:ollama.example.com",
        "https://\\api",
        "https://ollama.example.com\\api",
    ] {
        assert_eq!(
            normalize_base_url(Some(raw)),
            raw,
            "malformed base URL must not be rewritten: {raw}"
        );
        let cfg = OllamaChatConfig::new(Some(raw), "qwen3:32b", affinity.clone());
        let err = cfg
            .validate()
            .expect_err(&format!("malformed base URL must fail validation: {raw}"));
        assert!(
            matches!(err, OllamaError::InvalidConfig(_)),
            "expected InvalidConfig for {raw}, got {err:?}"
        );
    }
}

#[test]
fn query_and_fragment_base_urls_are_not_corrupted_and_fail_validation() {
    let affinity = ProviderAccountAffinity::new("account").unwrap();

    // Positive control: the same origin without query or fragment succeeds.
    let valid = OllamaChatConfig::new(
        Some("https://ollama.example.com"),
        "qwen3:32b",
        affinity.clone(),
    );
    assert_eq!(valid.endpoint_url, "https://ollama.example.com/api/chat");
    valid.validate().unwrap();

    for raw in [
        "https://ollama.example.com?tenant=1",
        "https://ollama.example.com?api_key=sk-secret-query-token",
        "https://ollama.example.com/api?tenant=1",
        "https://ollama.example.com/api/chat?tenant=1",
        "https://ollama.example.com?",
        "https://ollama.example.com#frag",
        "https://ollama.example.com/api/chat#secret-frag",
        "https://ollama.example.com#",
    ] {
        assert_eq!(
            normalize_base_url(Some(raw)),
            raw,
            "query/fragment URL must not have /api/chat appended into query or fragment: {raw}"
        );
        let cfg = OllamaChatConfig::new(Some(raw), "qwen3:32b", affinity.clone());
        let err = cfg
            .validate()
            .expect_err(&format!("query/fragment URL must fail validation: {raw}"));
        let message = err.to_string();
        assert!(
            message.contains("query") || message.contains("fragment"),
            "unexpected error for {raw}: {message}"
        );
        assert!(!message.contains("sk-secret-query-token"), "{message}");
        assert!(!message.contains("secret-frag"), "{message}");
        assert!(!message.contains("tenant=1"), "{message}");
    }
}

#[test]
fn validation_requires_api_chat_endpoint_path_and_rejects_userinfo_and_traversal() {
    let affinity = ProviderAccountAffinity::new("account").unwrap();

    // Positive control: valid `/api/chat` endpoints pass validation.
    for valid_endpoint in [
        "https://ollama.example.com/api/chat",
        "https://ollama.example.com/proxy/api/chat",
    ] {
        let mut cfg = OllamaChatConfig::new(None, "qwen3:32b", affinity.clone());
        cfg.endpoint_url = valid_endpoint.to_owned();
        cfg.validate().unwrap();
    }

    // Direct endpoints that do not end with `/api/chat` must fail validation.
    for bad_path in [
        "https://api/chat",
        "https://ollama.example.com",
        "https://ollama.example.com/",
        "https://ollama.example.com/api",
        "https://ollama.example.com/api/chat/",
        "https://ollama.example.com/myapi/chat",
    ] {
        let mut cfg = OllamaChatConfig::new(None, "qwen3:32b", affinity.clone());
        cfg.endpoint_url = bad_path.to_owned();
        let err = cfg.validate().expect_err(&format!(
            "non-/api/chat path must fail validation: {bad_path}"
        ));
        assert!(
            err.to_string().contains("/api/chat"),
            "unexpected error for {bad_path}: {err}"
        );
    }

    // Empty and non-empty embedded userinfo must be rejected without leaking secrets.
    for raw in [
        "https://@ollama.example.com",
        "https://user:secret-password@ollama.example.com",
    ] {
        assert_eq!(normalize_base_url(Some(raw)), raw, "{raw}");
        let cfg = OllamaChatConfig::new(Some(raw), "qwen3:32b", affinity.clone());
        let message = cfg.validate().unwrap_err().to_string();
        assert!(message.contains("userinfo"), "{message}");
        assert!(!message.contains("secret-password"), "{message}");
    }

    // Literal and percent-encoded path traversal segments must be rejected.
    for raw in [
        "https://ollama.example.com/prefix/../api",
        "https://ollama.example.com/%2e%2e/api",
        "https://ollama.example.com/%2f/api",
        "https://ollama.example.com/%5c/api",
    ] {
        assert_eq!(normalize_base_url(Some(raw)), raw, "{raw}");
        let cfg = OllamaChatConfig::new(Some(raw), "qwen3:32b", affinity.clone());
        let err = cfg
            .validate()
            .expect_err(&format!("path traversal must fail validation: {raw}"));
        assert!(
            matches!(err, OllamaError::InvalidConfig(_)),
            "expected InvalidConfig for {raw}, got {err:?}"
        );
    }
}
