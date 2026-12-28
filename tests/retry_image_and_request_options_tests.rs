//! Regression tests for `oms-provider-ollama`:
//! - Pre-delta transient HTTP retry (`408`/`424`/`429`/`502`/`503`/`504`/`529`, plus `500` on
//!   `https://ollama.com` only) with `Retry-After` / `retry-after-ms` while preserving
//!   `ScopedHttpCredentialBroker` and `RedirectPolicy::DenyAll` (`R9`, `R13`, `R19`).
//! - Non-retry invariants once any assistant delta (`TextDelta` or `ReasoningDelta`) has been
//!   emitted downstream (`R9`, `R13`), on request timeouts (`SdkError::TimedOut`), and on
//!   self-hosted local or LAN Ollama HTTP `500` responses.
//! - Safe benign empty-completion retry via `is_benign_empty_completion` without duplicate
//!   lifecycle events.
//! - Native multimodal `ImageRef` wire encoding (`message.images: ["<raw-base64>"]`) for both
//!   user messages and tool results, placeholder fallback when no resolver is configured, when
//!   `supports_vision` is `Some(false)`, or when an image is unsupported, oversized, empty,
//!   missing or not content-addressed, the limits of one request, and fail-closed rejection of
//!   tampered digests.
//! - `ModelRequestOptions` encoding (`SamplingParams`, `CacheRetention`, `ServiceTier`) and
//!   explicit `OllamaChatConfig::keep_alive` through `Provider::stream_turn_with_options`.

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    fmt::Write as _,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    AttemptId, AuthorizationDomain, BlobRef, BranchId, CacheRetention, CanonicalMessage,
    CapabilityEpoch, ContentBlock, ContentDigest, ExecutionOwner, HttpBrokerRequest,
    HttpBrokerResponse, LeaseEpoch, LogicalCallId, MessageRole, ModelRequestOptions, ModelRole,
    PolicyEpoch, ProviderAccountAffinity, ProviderEvent, ProviderFinishReason, ProviderRequestPlan,
    RedirectPolicy, RunId, SamplingParams, SecretHandleId, ServiceTier, SessionId, ToolCallSpec,
    ToolDescriptor, ToolOutcome, ToolOutput, ToolResultBlock, TurnId,
};
use oms_provider_ollama::{
    AtomicEpochProvider, EncodeOptions, EpochProvider, EpochSnapshot, FixedClock, ImageEncodeError,
    ImagePayloadLookup, ImagePayloadResolver, InMemoryImagePayloadResolver,
    MAX_OLLAMA_SHOW_RESPONSE_BYTES, OllamaChatConfig, OllamaChatProvider, OllamaError, RetryPolicy,
    encode_ollama_chat_request_with_options,
};
use oms_provider_support::{MAX_INLINE_IMAGE_BYTES, encode_base64, estimate_plan_tokens};
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, Provider, SdkError};
use oms_security_runtime::{
    BrokerSecretEntry, LiveEpochFence, ProtectedSecret, ScopedHttpCredentialBroker,
    StreamingLiteralRedactor, canonical_origin,
};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::{Notify, Semaphore, mpsc},
    time::Instant,
};
use url::Url;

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
        let read_len = stream.read(&mut tmp).await.expect("read HTTP request");
        if read_len == 0 {
            break buf.len();
        }
        buf.extend_from_slice(&tmp[..read_len]);
        if let Some(pos) = buf.windows(4).position(|window| window == b"\r\n\r\n") {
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

type ScriptedHttpResponse<'a> = (&'a str, &'a [(&'a str, &'a str)], &'a str);

async fn write_http_response(
    socket: &mut TcpStream,
    status_line: &str,
    extra_headers: &[(&str, &str)],
    body: &str,
) {
    let mut head = format!("HTTP/1.1 {status_line}\r\nContent-Type: application/x-ndjson\r\n");
    for (name, value) in extra_headers {
        head.push_str(name);
        head.push_str(": ");
        head.push_str(value);
        head.push_str("\r\n");
    }
    write!(
        head,
        "Content-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )
    .unwrap();
    socket.write_all(head.as_bytes()).await.unwrap();
    socket.write_all(body.as_bytes()).await.unwrap();
    drop(socket.shutdown().await);
}

fn user_message(entry_id: u64, content: Vec<ContentBlock>) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: entry_id.checked_sub(1).filter(|parent| *parent > 0),
        turn_id: TurnId::new(entry_id),
        role: MessageRole::User,
        content,
        created_at_unix_ms: 1_750_000_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn make_plan(turn_id: u64, model: &str, messages: Vec<CanonicalMessage>) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::new(turn_id),
        attempt_id: AttemptId::initial(),
        model: model.to_owned(),
        messages,
        tools: Vec::new(),
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-ollama-retry").unwrap(),
        plan_digest: ContentDigest::sha256_of(format!("ollama-plan-{turn_id}").as_bytes()),
    }
}

fn simple_user_plan(prompt: &str) -> ProviderRequestPlan {
    make_plan(
        1,
        "qwen3:32b",
        vec![user_message(
            1,
            vec![ContentBlock::Text {
                text: prompt.to_owned(),
            }],
        )],
    )
}

async fn drain_events(mut rx: mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    let mut out = Vec::new();
    while let Some(event) = rx.recv().await {
        out.push(event);
    }
    out
}

enum ScriptedStep {
    BrokerError(SdkError),
    HttpStream {
        status: u16,
        headers: BTreeMap<String, String>,
        chunks: Vec<Result<Vec<u8>, SdkError>>,
    },
}

enum ScriptedProbeStep {
    BrokerError(SdkError),
    HttpStream {
        status: u16,
        headers: BTreeMap<String, String>,
        final_url: String,
        redirect_count: u8,
        chunks: Vec<Result<Vec<u8>, SdkError>>,
    },
}

#[derive(Default)]
struct ScriptedRetryBroker {
    steps: Mutex<VecDeque<ScriptedStep>>,
    attempts: AtomicUsize,
    on_attempt: Option<Arc<Notify>>,
    probe_responses: Mutex<VecDeque<ScriptedProbeStep>>,
    probe_requests: Mutex<Vec<HttpBrokerRequest>>,
    stream_requests: Mutex<Vec<HttpBrokerRequest>>,
}

impl ScriptedRetryBroker {
    fn with_notify(notify: Arc<Notify>) -> Self {
        Self {
            steps: Mutex::new(VecDeque::new()),
            attempts: AtomicUsize::new(0),
            on_attempt: Some(notify),
            probe_responses: Mutex::new(VecDeque::new()),
            probe_requests: Mutex::new(Vec::new()),
            stream_requests: Mutex::new(Vec::new()),
        }
    }

    fn push_error(&self, error: SdkError) {
        self.steps
            .lock()
            .unwrap()
            .push_back(ScriptedStep::BrokerError(error));
    }

    fn push_http(
        &self,
        status: u16,
        headers: &[(&str, &str)],
        chunks: Vec<Result<Vec<u8>, SdkError>>,
    ) {
        let header_map = headers
            .iter()
            .map(|(key, val)| ((*key).to_owned(), (*val).to_owned()))
            .collect();
        self.steps
            .lock()
            .unwrap()
            .push_back(ScriptedStep::HttpStream {
                status,
                headers: header_map,
                chunks,
            });
    }

    fn push_probe(&self, response: Result<HttpBrokerResponse, SdkError>) {
        let step = match response {
            Ok(response) => ScriptedProbeStep::HttpStream {
                status: response.status,
                headers: response.headers,
                final_url: response.final_url,
                redirect_count: response.redirect_count,
                chunks: vec![Ok(response.body)],
            },
            Err(error) => ScriptedProbeStep::BrokerError(error),
        };
        self.probe_responses.lock().unwrap().push_back(step);
    }

    fn push_probe_stream(&self, status: u16, chunks: Vec<Result<Vec<u8>, SdkError>>) {
        self.probe_responses
            .lock()
            .unwrap()
            .push_back(ScriptedProbeStep::HttpStream {
                status,
                headers: BTreeMap::new(),
                final_url: "http://127.0.0.1:11434/api/show".to_owned(),
                redirect_count: 0,
                chunks,
            });
    }

    fn probe_requests(&self) -> Vec<HttpBrokerRequest> {
        self.probe_requests.lock().unwrap().clone()
    }

    fn stream_requests(&self) -> Vec<HttpBrokerRequest> {
        self.stream_requests.lock().unwrap().clone()
    }

    fn attempt_count(&self) -> usize {
        self.attempts.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl HttpCredentialBroker for ScriptedRetryBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        panic!("scripted broker requests must use streaming HTTP")
    }

    async fn execute_http_stream(
        &self,
        req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        if req.url.ends_with("/api/show") {
            self.probe_requests.lock().unwrap().push(req);
            let step = self
                .probe_responses
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| {
                    ScriptedProbeStep::BrokerError(SdkError::Internal(
                        "no scripted capability probe".to_owned(),
                    ))
                });
            return match step {
                ScriptedProbeStep::BrokerError(error) => Err(error),
                ScriptedProbeStep::HttpStream {
                    status,
                    headers,
                    final_url,
                    redirect_count,
                    chunks,
                } => {
                    let (sender, receiver) = mpsc::channel(chunks.len().max(1));
                    for chunk in chunks {
                        sender.try_send(chunk).unwrap();
                    }
                    Ok(HttpBrokerStreamResponse {
                        status,
                        headers,
                        final_url,
                        redirect_count,
                        chunks: receiver,
                    })
                }
            };
        }
        self.stream_requests.lock().unwrap().push(req.clone());
        self.attempts.fetch_add(1, Ordering::SeqCst);
        if let Some(ref notify) = self.on_attempt {
            notify.notify_one();
        }
        let step = self
            .steps
            .lock()
            .unwrap()
            .pop_front()
            .expect("scripted broker ran out of responses");
        match step {
            ScriptedStep::BrokerError(err) => Err(err),
            ScriptedStep::HttpStream {
                status,
                headers,
                chunks,
            } => {
                let (sender, receiver) = mpsc::channel(chunks.len().max(1));
                for chunk in chunks {
                    sender.try_send(chunk).unwrap();
                }
                Ok(HttpBrokerStreamResponse {
                    status,
                    headers,
                    final_url: req.url,
                    redirect_count: 0,
                    chunks: receiver,
                })
            }
        }
    }
}

struct BlockingProbeBroker {
    count: AtomicUsize,
    started: Notify,
    release: Semaphore,
}

impl BlockingProbeBroker {
    fn new() -> Self {
        Self {
            count: AtomicUsize::new(0),
            started: Notify::new(),
            release: Semaphore::new(0),
        }
    }

    async fn wait_for_probe_count(&self, expected: usize) {
        while self.count.load(Ordering::SeqCst) < expected {
            self.started.notified().await;
        }
    }

    fn release_probes(&self, count: usize) {
        self.release.add_permits(count);
    }
}

#[async_trait]
impl HttpCredentialBroker for BlockingProbeBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        panic!("blocking broker requests must use streaming HTTP")
    }

    async fn execute_http_stream(
        &self,
        req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        let body = if req.url.ends_with("/api/show") {
            self.count.fetch_add(1, Ordering::SeqCst);
            self.started.notify_one();
            let permit = self
                .release
                .acquire()
                .await
                .map_err(|_| SdkError::Internal("probe release closed".to_owned()))?;
            permit.forget();
            br#"{"capabilities":["vision"]}"#.to_vec()
        } else {
            b"{\"message\":{\"role\":\"assistant\",\"content\":\"ok\"},\"done\":true,\"done_reason\":\"stop\"}\n"
                .to_vec()
        };
        let (sender, chunks) = mpsc::channel(1);
        sender.try_send(Ok(body)).unwrap();
        Ok(HttpBrokerStreamResponse {
            status: 200,
            headers: BTreeMap::new(),
            final_url: req.url,
            redirect_count: 0,
            chunks,
        })
    }
}

struct StubTooLargeResolver {
    reported_bytes: usize,
    calls: AtomicUsize,
}

impl ImagePayloadResolver for StubTooLargeResolver {
    fn resolve_image_bytes(
        &self,
        _blob_ref: &BlobRef,
        _media_type: &str,
        _max_bytes: usize,
    ) -> ImagePayloadLookup {
        self.calls.fetch_add(1, Ordering::SeqCst);
        ImagePayloadLookup::TooLarge {
            byte_len: self.reported_bytes,
        }
    }
}

/// Refuses every request with HTTP 503 and replaces the lease of the session meanwhile.
struct LeaseReplacingBroker {
    epochs: Arc<AtomicEpochProvider>,
    seen: Mutex<Vec<LeaseEpoch>>,
}

#[async_trait]
impl HttpCredentialBroker for LeaseReplacingBroker {
    async fn execute_http(&self, req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        self.seen.lock().unwrap().push(req.lease_epoch);

        let current = self.epochs.current_epochs();
        self.epochs.set(EpochSnapshot {
            lease_epoch: LeaseEpoch::new(current.lease_epoch.as_u64() + 1),
            ..current
        });
        Ok(HttpBrokerResponse {
            status: 503,
            headers: BTreeMap::new(),
            body: b"{\"error\":\"overloaded\"}".to_vec(),
            final_url: req.url,
            redirect_count: 0,
        })
    }
}

#[tokio::test(start_paused = true)]
async fn a_retry_keeps_the_epochs_of_the_turn() {
    let epochs = Arc::new(AtomicEpochProvider::new(EpochSnapshot {
        lease_epoch: LeaseEpoch::new(10),
        policy_epoch: PolicyEpoch::new(3),
        capability_epoch: CapabilityEpoch::new(7),
    }));
    let broker = Arc::new(LeaseReplacingBroker {
        epochs: epochs.clone(),
        seen: Mutex::default(),
    });
    let config = OllamaChatConfig::new(
        None,
        "qwen3:32b",
        ProviderAccountAffinity::new("acct-epochs").unwrap(),
    )
    .with_retry_policy(RetryPolicy::default().with_max_attempts(2));
    let provider = OllamaChatProvider::new(config, broker.clone())
        .unwrap()
        .with_epoch_provider(epochs);

    let (tx, _rx) = mpsc::channel(8);
    provider
        .stream_turn_typed(simple_user_plan("retry"), tx)
        .await
        .unwrap_err();
    assert_eq!(*broker.seen.lock().unwrap(), [LeaseEpoch::new(10); 2]);
}

#[tokio::test(start_paused = true)]
async fn a_too_long_prompt_is_not_retried_even_when_a_header_asks_for_it() {
    let broker = Arc::new(ScriptedRetryBroker::default());
    for _ in 0..2 {
        broker.push_http(
            400,
            &[("x-should-retry", "true")],
            vec![Ok(
                br#"{"error":"the input length exceeds the context length"}"#.to_vec(),
            )],
        );
    }
    let config = OllamaChatConfig::new(
        None,
        "qwen3:32b",
        ProviderAccountAffinity::new("acct-overflow").unwrap(),
    )
    .with_retry_policy(RetryPolicy::default().with_max_attempts(2));
    let provider = OllamaChatProvider::new(config, broker.clone()).unwrap();

    let (tx, _rx) = mpsc::channel(8);
    let error = provider
        .stream_turn(simple_user_plan("too long"), tx)
        .await
        .unwrap_err();
    assert!(
        matches!(
            error,
            SdkError::ProviderRejected {
                status: 400,
                retryable: false,
                context_overflow: true,
                ..
            }
        ),
        "{error:?}"
    );
    assert_eq!(broker.attempt_count(), 1);
}

// ============================================================================
// Pre-Delta Transient HTTP Retry & Empty-Completion Retry
// ============================================================================

#[tokio::test]
async fn pre_delta_transient_http_statuses_retry_with_retry_after_and_broker_auth() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");
    let endpoint = format!("http://{addr}/api/chat");

    let captured = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
    let captured_srv = Arc::clone(&captured);

    let server = tokio::spawn(async move {
        let scripted: [ScriptedHttpResponse<'_>; 4] = [
            (
                "429 Too Many Requests",
                &[("Retry-After", "0.05")],
                "{\"error\":\"rate limited\"}",
            ),
            (
                "529 Site Overloaded",
                &[("retry-after-ms", "40")],
                "{\"error\":\"overloaded\"}",
            ),
            (
                "503 Service Unavailable",
                &[("Retry-After", "0")],
                "{\"error\":\"temporarily unavailable\"}",
            ),
            (
                "200 OK",
                &[],
                "{\"message\":{\"role\":\"assistant\",\"content\":\"Recovered after backoff\"},\"done\":true,\"done_reason\":\"stop\",\"prompt_eval_count\":12,\"eval_count\":4}\n",
            ),
        ];

        for (status_line, headers, body) in scripted {
            let (mut socket, _) = listener.accept().await.unwrap();
            let req = read_http_request(&mut socket).await;
            captured_srv.lock().unwrap().push(req);
            write_http_response(&mut socket, status_line, headers, body).await;
        }
    });

    let raw_token = "ollama-retry-secret-token-998877";
    let handle = SecretHandleId::new("ollama-api-key").unwrap();
    let parsed_endpoint = Url::parse(&endpoint).unwrap();
    let origin = canonical_origin(&parsed_endpoint).unwrap();
    let redactor = StreamingLiteralRedactor::with_default_limit(vec![ProtectedSecret::new(
        "ollama-api-key",
        raw_token.as_bytes().to_vec(),
        b"[REDACTED]".to_vec(),
    )])
    .unwrap();
    let broker = Arc::new(
        ScopedHttpCredentialBroker::new(LiveEpochFence::initial())
            .unwrap()
            .with_redactor(redactor)
            .unwrap(),
    );
    broker
        .register_secret(
            BrokerSecretEntry::new(
                handle.clone(),
                raw_token,
                vec![origin],
                vec!["/api/chat".to_owned()],
            )
            .unwrap(),
        )
        .unwrap();

    let policy = RetryPolicy::default()
        .with_max_attempts(4)
        .with_base_delay(Duration::from_millis(5))
        .with_max_delay(Duration::from_millis(200))
        .with_max_total_wait(Duration::from_secs(2));

    let cfg = OllamaChatConfig::new(
        Some(&base_url),
        "qwen3:32b",
        ProviderAccountAffinity::new("acct-retry-cloud").unwrap(),
    )
    .with_secret_handle(handle)
    .with_retry_policy(policy);
    assert_eq!(cfg.redirect_policy, RedirectPolicy::DenyAll);

    let provider = OllamaChatProvider::new(cfg, broker)
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(1_750_000_000_000)));

    let started = Instant::now();
    let (tx, rx) = mpsc::channel(32);
    let result = Provider::stream_turn(&provider, simple_user_plan("retry please"), tx)
        .await
        .expect("transient 429/529/503 responses must retry and succeed");
    let elapsed = started.elapsed();
    let events = drain_events(rx).await;
    server.await.unwrap();

    assert_eq!(result.finish_reason, ProviderFinishReason::Stop);
    assert_eq!(
        result.assistant_content,
        vec![ContentBlock::Text {
            text: "Recovered after backoff".to_owned()
        }]
    );
    assert!(
        elapsed >= Duration::from_millis(80),
        "expected Retry-After delays (50ms + 40ms) to be honored, elapsed={elapsed:?}"
    );

    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 4);
    for req in reqs.iter() {
        assert!(req.request_line.starts_with("POST /api/chat "));
        assert_eq!(
            req.headers.get("authorization").map(String::as_str),
            Some("Bearer ollama-retry-secret-token-998877")
        );
    }

    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::RequestAcknowledged { .. }))
            .count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::UsageUpdate(_)))
            .count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::Completed(_)))
            .count(),
        1
    );
}

#[tokio::test]
async fn pre_delta_retry_covers_all_transient_codes_and_respects_non_retryable_headers() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");
    let request_count = Arc::new(AtomicUsize::new(0));
    let request_count_srv = Arc::clone(&request_count);

    let server = tokio::spawn(async move {
        let responses: [ScriptedHttpResponse<'_>; 10] = [
            // Batch A: 408 -> 424 -> 502 -> 503 -> 504 -> 200 OK
            ("408 Request Timeout", &[], "{\"error\":\"timeout\"}"),
            ("424 Failed Dependency", &[], "{\"error\":\"dependency\"}"),
            ("502 Bad Gateway", &[], "{\"error\":\"bad gateway\"}"),
            ("503 Service Unavailable", &[], "{\"error\":\"queue full\"}"),
            (
                "504 Gateway Timeout",
                &[],
                "{\"error\":\"gateway timeout\"}",
            ),
            (
                "200 OK",
                &[],
                "{\"message\":{\"role\":\"assistant\",\"content\":\"All transient recovered\"},\"done\":true,\"done_reason\":\"stop\"}\n",
            ),
            // Batch B: 500 on local loopback Ollama -> must NOT retry (may be model load crash)
            (
                "500 Internal Server Error",
                &[],
                "{\"error\":\"model runner crashed\"}",
            ),
            // Batch C: 503 with X-Should-Retry: false -> must NOT retry
            (
                "503 Service Unavailable",
                &[("X-Should-Retry", "false")],
                "{\"error\":\"do not retry\"}",
            ),
            // Batch D: 429 with zero quota header -> must NOT retry
            (
                "429 Too Many Requests",
                &[("x-ratelimit-limit-requests", "0"), ("Retry-After", "1")],
                "{\"error\":\"quota exhausted\"}",
            ),
            // Batch E: 400 Bad Request -> must NOT retry
            ("400 Bad Request", &[], "{\"error\":\"bad request\"}"),
        ];

        for (status_line, headers, body) in responses {
            let (mut socket, _) = listener.accept().await.unwrap();
            request_count_srv.fetch_add(1, Ordering::SeqCst);
            let _req = read_http_request(&mut socket).await;
            write_http_response(&mut socket, status_line, headers, body).await;
        }
    });

    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    let fast_policy = RetryPolicy::default()
        .with_max_attempts(6)
        .with_base_delay(Duration::from_millis(1))
        .with_max_delay(Duration::from_millis(5))
        .with_max_total_wait(Duration::from_secs(1));
    let cfg = OllamaChatConfig::new(
        Some(&base_url),
        "qwen3:32b",
        ProviderAccountAffinity::new("acct-transient-matrix").unwrap(),
    )
    .with_retry_policy(fast_policy);
    let provider = OllamaChatProvider::new(cfg, broker).unwrap();

    // Batch A succeeds on attempt 6 after 408/424/502/503/504.
    let (tx_ok, _rx_ok) = mpsc::channel(16);
    let ok = provider
        .stream_turn_typed(simple_user_plan("transient matrix"), tx_ok)
        .await
        .unwrap();
    assert_eq!(
        ok.assistant_content,
        vec![ContentBlock::Text {
            text: "All transient recovered".to_owned()
        }]
    );
    assert_eq!(request_count.load(Ordering::SeqCst), 6);

    // Batch B: local HTTP 500 fails immediately after 1 request.
    let (tx_500, _rx_500) = mpsc::channel(16);
    let err_500 = provider
        .stream_turn_typed(simple_user_plan("local 500"), tx_500)
        .await
        .unwrap_err();
    assert!(matches!(
        err_500,
        OllamaError::HttpStatus { status: 500, .. }
    ));
    assert_eq!(request_count.load(Ordering::SeqCst), 7);

    // Batch C: X-Should-Retry: false fails immediately after 1 request.
    let (tx_no_retry, _rx_no_retry) = mpsc::channel(16);
    let err_no_retry = provider
        .stream_turn_typed(simple_user_plan("no retry header"), tx_no_retry)
        .await
        .unwrap_err();
    assert!(matches!(
        err_no_retry,
        OllamaError::HttpStatus { status: 503, .. }
    ));
    assert_eq!(request_count.load(Ordering::SeqCst), 8);

    // Batch D: 429 zero-quota fails immediately after 1 request.
    let (tx_zero_quota, _rx_zero_quota) = mpsc::channel(16);
    let err_zero = provider
        .stream_turn_typed(simple_user_plan("zero quota"), tx_zero_quota)
        .await
        .unwrap_err();
    assert!(matches!(
        err_zero,
        OllamaError::HttpStatus { status: 429, .. }
    ));
    assert_eq!(request_count.load(Ordering::SeqCst), 9);

    // Batch E: 400 Bad Request fails immediately after 1 request.
    let (tx_bad, _rx_bad) = mpsc::channel(16);
    let err_bad = provider
        .stream_turn_typed(simple_user_plan("bad request"), tx_bad)
        .await
        .unwrap_err();
    assert!(matches!(
        err_bad,
        OllamaError::HttpStatus { status: 400, .. }
    ));
    assert_eq!(request_count.load(Ordering::SeqCst), 10);

    server.await.unwrap();
}

#[tokio::test(start_paused = true)]
async fn pre_delta_retry_honors_integer_retry_after_and_imf_fixdate_timestamps() {
    // 2024-02-29T00:00:00Z = 1_709_164_800_000 ms
    let clock = Arc::new(FixedClock::new(1_709_164_800_000));
    let broker = Arc::new(ScriptedRetryBroker::default());
    broker.push_http(
        429,
        &[("Retry-After", "3")],
        vec![Ok(b"{\"error\":\"slow down\"}".to_vec())],
    );
    // 4 seconds after FixedClock timestamp (2024-02-29T00:00:04 GMT)
    broker.push_http(
        503,
        &[("Retry-After", "Thu, 29 Feb 2024 00:00:04 GMT")],
        vec![Ok(b"{\"error\":\"warming up\"}".to_vec())],
    );
    broker.push_http(
        200,
        &[],
        vec![Ok(
            b"{\"message\":{\"role\":\"assistant\",\"content\":\"Ready\"},\"done\":true,\"done_reason\":\"stop\"}\n"
                .to_vec(),
        )],
    );

    let cfg = OllamaChatConfig::new(
        None,
        "qwen3:32b",
        ProviderAccountAffinity::new("acct-imf").unwrap(),
    );
    let policy = RetryPolicy::default()
        .with_max_attempts(4)
        .with_base_delay(Duration::from_millis(100))
        .with_max_delay(Duration::from_secs(10))
        .with_max_total_wait(Duration::from_secs(20));

    let provider =
        OllamaChatProvider::new(cfg, Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>)
            .unwrap()
            .with_clock(clock)
            .with_retry_policy(policy);

    let started = Instant::now();
    let (tx, _rx) = mpsc::channel(16);
    let turn = provider
        .stream_turn_typed(simple_user_plan("wait for fixdate"), tx)
        .await
        .unwrap();
    let elapsed = started.elapsed();

    assert_eq!(broker.attempt_count(), 3);
    assert_eq!(
        turn.assistant_content,
        vec![ContentBlock::Text {
            text: "Ready".to_owned()
        }]
    );
    assert!(
        elapsed >= Duration::from_secs(7),
        "expected paused clock to advance >= 7s (3s + 4s), got {elapsed:?}"
    );
}

#[tokio::test]
async fn pre_delta_retry_preserves_deny_all_redirect_rejection_without_retrying() {
    let canary_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let canary_addr = canary_listener.local_addr().unwrap();
    let canary_hits = Arc::new(AtomicUsize::new(0));
    let canary_hits_srv = Arc::clone(&canary_hits);

    let _canary_task = tokio::spawn(async move {
        while let Ok((mut socket, _)) = canary_listener.accept().await {
            canary_hits_srv.fetch_add(1, Ordering::SeqCst);
            drop(socket.shutdown().await);
        }
    });

    let origin_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin_addr = origin_listener.local_addr().unwrap();
    let base_url = format!("http://{origin_addr}");
    let redirect_target = format!("http://{canary_addr}/steal");
    let origin_hits = Arc::new(AtomicUsize::new(0));
    let origin_hits_srv = Arc::clone(&origin_hits);

    let origin_task = tokio::spawn(async move {
        // Attempt 1: 429 retryable
        {
            let (mut socket, _) = origin_listener.accept().await.unwrap();
            origin_hits_srv.fetch_add(1, Ordering::SeqCst);
            let _req = read_http_request(&mut socket).await;
            write_http_response(
                &mut socket,
                "429 Too Many Requests",
                &[("retry-after-ms", "5")],
                "{\"error\":\"retry once\"}",
            )
            .await;
        }
        // Attempt 2: 302 redirect -> must fail closed immediately without further retries!
        {
            let (mut socket, _) = origin_listener.accept().await.unwrap();
            origin_hits_srv.fetch_add(1, Ordering::SeqCst);
            let _req = read_http_request(&mut socket).await;
            write_http_response(
                &mut socket,
                "302 Found",
                &[("Location", &redirect_target)],
                "",
            )
            .await;
        }
    });

    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    let cfg = OllamaChatConfig::new(
        Some(&base_url),
        "qwen3:32b",
        ProviderAccountAffinity::new("acct-redirect-retry").unwrap(),
    )
    .with_retry_policy(
        RetryPolicy::default()
            .with_max_attempts(4)
            .with_base_delay(Duration::from_millis(2))
            .with_max_delay(Duration::from_millis(20)),
    );
    let provider = OllamaChatProvider::new(cfg, broker).unwrap();

    let (tx, _rx) = mpsc::channel(16);
    let err = provider
        .stream_turn_typed(simple_user_plan("no redirects"), tx)
        .await
        .expect_err("302 redirect on retry attempt MUST fail closed");
    origin_task.await.unwrap();

    assert!(matches!(
        err,
        OllamaError::Broker(SdkError::CapabilityDenied(_))
    ));
    assert_eq!(origin_hits.load(Ordering::SeqCst), 2);
    assert_eq!(canary_hits.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn retry_policy_no_retry_stops_after_first_transient_failure() {
    let broker = Arc::new(ScriptedRetryBroker::default());
    broker.push_http(
        503,
        &[("Retry-After", "1")],
        vec![Ok(b"{\"error\":\"unavailable\"}".to_vec())],
    );

    let cfg = OllamaChatConfig::new(
        None,
        "qwen3:32b",
        ProviderAccountAffinity::new("acct-no-retry").unwrap(),
    )
    .with_retry_policy(RetryPolicy::no_retry());
    let provider =
        OllamaChatProvider::new(cfg, Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>).unwrap();

    let (tx, _rx) = mpsc::channel(16);
    let err = provider
        .stream_turn_typed(simple_user_plan("single shot"), tx)
        .await
        .unwrap_err();
    assert!(matches!(err, OllamaError::HttpStatus { status: 503, .. }));
    assert_eq!(broker.attempt_count(), 1);
}

#[tokio::test]
async fn mid_stream_disconnect_after_text_or_reasoning_delta_never_retries() {
    // Case A: TextDelta already emitted before ConnectionLost -> MUST NOT retry (R9/R13).
    let text_broker = Arc::new(ScriptedRetryBroker::default());
    text_broker.push_http(
        200,
        &[],
        vec![
            Ok(
                b"{\"message\":{\"role\":\"assistant\",\"content\":\"Partial \"},\"done\":false}\n"
                    .to_vec(),
            ),
            Err(SdkError::connection_lost("peer closed mid-stream")),
        ],
    );
    // Queue a second response that MUST NOT be consumed if post-delta retry is blocked.
    text_broker.push_http(
        200,
        &[],
        vec![Ok(
            b"{\"message\":{\"role\":\"assistant\",\"content\":\"Duplicate\"},\"done\":true}\n"
                .to_vec(),
        )],
    );

    let fast_policy = RetryPolicy::default()
        .with_max_attempts(4)
        .with_base_delay(Duration::from_millis(1))
        .with_max_delay(Duration::from_millis(10));
    let cfg = OllamaChatConfig::new(
        None,
        "qwen3:32b",
        ProviderAccountAffinity::new("acct-post-delta").unwrap(),
    )
    .with_retry_policy(fast_policy);

    let provider_text = OllamaChatProvider::new(
        cfg.clone(),
        Arc::clone(&text_broker) as Arc<dyn HttpCredentialBroker>,
    )
    .unwrap();
    let (tx_text, rx_text) = mpsc::channel(16);
    let err_text = provider_text
        .stream_turn_typed(simple_user_plan("stream then drop"), tx_text)
        .await
        .expect_err("mid-stream disconnect after TextDelta must fail without retry");
    let events_text = drain_events(rx_text).await;

    assert!(matches!(
        err_text,
        OllamaError::Broker(SdkError::ConnectionLost(_))
    ));
    assert_eq!(text_broker.attempt_count(), 1);
    assert!(
        events_text.iter().any(
            |event| matches!(event, ProviderEvent::TextDelta { delta } if delta == "Partial ")
        )
    );
    assert!(
        !events_text
            .iter()
            .any(|event| matches!(event, ProviderEvent::Completed(_)))
    );

    // Case B: ReasoningDelta already emitted before TimedOut -> MUST NOT retry (R9/R13).
    let think_broker = Arc::new(ScriptedRetryBroker::default());
    think_broker.push_http(
        200,
        &[],
        vec![
            Ok(
                b"{\"message\":{\"role\":\"assistant\",\"thinking\":\"Step 1\",\"content\":\"\"},\"done\":false}\n"
                    .to_vec(),
            ),
            Err(SdkError::TimedOut("stream idle timeout".to_owned())),
        ],
    );
    think_broker.push_http(
        200,
        &[],
        vec![Ok(
            b"{\"message\":{\"role\":\"assistant\",\"content\":\"Should not run\"},\"done\":true}\n"
                .to_vec(),
        )],
    );

    let provider_think = OllamaChatProvider::new(
        cfg,
        Arc::clone(&think_broker) as Arc<dyn HttpCredentialBroker>,
    )
    .unwrap();
    let (tx_think, rx_think) = mpsc::channel(16);
    let err_think = provider_think
        .stream_turn_typed(simple_user_plan("think then timeout"), tx_think)
        .await
        .expect_err("mid-stream timeout after ReasoningDelta must fail without retry");
    let events_think = drain_events(rx_think).await;

    assert!(matches!(
        err_think,
        OllamaError::Broker(SdkError::TimedOut(_))
    ));
    assert_eq!(think_broker.attempt_count(), 1);
    assert!(events_think.iter().any(
        |event| matches!(event, ProviderEvent::ReasoningDelta { delta } if delta == "Step 1")
    ));
}

#[tokio::test]
async fn pre_delta_connection_lost_retries_while_timeout_fails_immediately() {
    let broker = Arc::new(ScriptedRetryBroker::default());
    broker.push_http(
        200,
        &[],
        vec![
            Ok(
                b"{\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"done\":false}\n"
                    .to_vec(),
            ),
            Err(SdkError::connection_lost("reset before any delta")),
        ],
    );
    broker.push_http(
        200,
        &[],
        vec![Ok(
            b"{\"message\":{\"role\":\"assistant\",\"content\":\"Clean second attempt\"},\"done\":true,\"done_reason\":\"stop\"}\n"
                .to_vec(),
        )],
    );

    let policy = RetryPolicy::default()
        .with_max_attempts(4)
        .with_base_delay(Duration::from_millis(1))
        .with_max_delay(Duration::from_millis(5));
    let cfg = OllamaChatConfig::new(
        None,
        "qwen3:32b",
        ProviderAccountAffinity::new("acct-pre-delta-transport").unwrap(),
    )
    .with_retry_policy(policy);
    let provider = OllamaChatProvider::new(
        cfg.clone(),
        Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>,
    )
    .unwrap();

    let (tx, rx) = mpsc::channel(16);
    let result = provider
        .stream_turn_typed(simple_user_plan("recover connection drop"), tx)
        .await
        .unwrap();
    let events = drain_events(rx).await;

    assert_eq!(broker.attempt_count(), 2);
    assert_eq!(
        result.assistant_content,
        vec![ContentBlock::Text {
            text: "Clean second attempt".to_owned()
        }]
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::RequestAcknowledged { .. }))
            .count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::Completed(_)))
            .count(),
        1
    );

    // TimedOut before response headers must NOT retry (retrying would restart model load).
    let timeout_broker = Arc::new(ScriptedRetryBroker::default());
    timeout_broker.push_error(SdkError::TimedOut("model load timeout".to_owned()));
    timeout_broker.push_http(
        200,
        &[],
        vec![Ok(
            b"{\"message\":{\"role\":\"assistant\",\"content\":\"Must not run\"},\"done\":true,\"done_reason\":\"stop\"}\n"
                .to_vec(),
        )],
    );
    let timeout_provider = OllamaChatProvider::new(
        cfg,
        Arc::clone(&timeout_broker) as Arc<dyn HttpCredentialBroker>,
    )
    .unwrap();
    let (tx_to, _rx_to) = mpsc::channel(8);
    let err = timeout_provider
        .stream_turn_typed(simple_user_plan("slow model load"), tx_to)
        .await
        .expect_err("TimedOut must fail immediately without retrying");
    assert!(matches!(err, OllamaError::Broker(SdkError::TimedOut(_))));
    assert_eq!(timeout_broker.attempt_count(), 1);
}

#[tokio::test]
async fn benign_empty_completion_retries_and_recovers_without_duplicate_events() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");
    let request_count = Arc::new(AtomicUsize::new(0));
    let request_count_srv = Arc::clone(&request_count);

    let server = tokio::spawn(async move {
        let bodies = [
            "{\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"done\":true,\"done_reason\":\"stop\",\"prompt_eval_count\":20,\"eval_count\":0}\n",
            "{\"message\":{\"role\":\"assistant\",\"content\":\"Recovered from empty\"},\"done\":true,\"done_reason\":\"stop\",\"prompt_eval_count\":20,\"eval_count\":4}\n",
        ];
        for body in bodies {
            let (mut socket, _) = listener.accept().await.unwrap();
            request_count_srv.fetch_add(1, Ordering::SeqCst);
            let _req = read_http_request(&mut socket).await;
            write_http_response(&mut socket, "200 OK", &[], body).await;
        }
    });

    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    let cfg = OllamaChatConfig::new(
        Some(&base_url),
        "qwen3:32b",
        ProviderAccountAffinity::new("acct-empty-recover").unwrap(),
    )
    .with_retry_policy(
        RetryPolicy::default()
            .with_base_delay(Duration::from_millis(1))
            .with_max_delay(Duration::from_millis(10))
            .with_empty_completion_retries(2),
    );
    let provider = OllamaChatProvider::new(cfg, broker).unwrap();

    let (tx, rx) = mpsc::channel(32);
    let result = provider
        .stream_turn_typed(simple_user_plan("recover empty"), tx)
        .await
        .unwrap();
    let events = drain_events(rx).await;
    server.await.unwrap();

    assert_eq!(request_count.load(Ordering::SeqCst), 2);
    assert_eq!(
        result.assistant_content,
        vec![ContentBlock::Text {
            text: "Recovered from empty".to_owned()
        }]
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::RequestAcknowledged { .. }))
            .count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::UsageUpdate(_)))
            .count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::Completed(_)))
            .count(),
        1
    );
}

#[tokio::test]
async fn empty_completion_exhaustion_and_non_benign_cases_commit_once_without_over_retrying() {
    // Exhausted budget commits terminal events exactly once.
    let broker_exhausted = Arc::new(ScriptedRetryBroker::default());
    let empty_stop = b"{\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"done\":true,\"done_reason\":\"stop\",\"prompt_eval_count\":10,\"eval_count\":0}\n".to_vec();
    broker_exhausted.push_http(200, &[], vec![Ok(empty_stop.clone())]);
    broker_exhausted.push_http(200, &[], vec![Ok(empty_stop)]);

    let policy = RetryPolicy::default()
        .with_base_delay(Duration::from_millis(1))
        .with_max_delay(Duration::from_millis(5))
        .with_empty_completion_retries(1);
    let cfg = OllamaChatConfig::new(
        None,
        "qwen3:32b",
        ProviderAccountAffinity::new("acct-empty-bounds").unwrap(),
    )
    .with_retry_policy(policy);
    let provider_exhausted = OllamaChatProvider::new(
        cfg.clone(),
        Arc::clone(&broker_exhausted) as Arc<dyn HttpCredentialBroker>,
    )
    .unwrap();

    let (tx_exh, rx_exh) = mpsc::channel(16);
    let exhausted_result = provider_exhausted
        .stream_turn_typed(simple_user_plan("still empty"), tx_exh)
        .await
        .unwrap();
    let events_exh = drain_events(rx_exh).await;
    assert_eq!(broker_exhausted.attempt_count(), 2);
    assert_eq!(exhausted_result.assistant_content, Vec::new());
    assert_eq!(
        events_exh
            .iter()
            .filter(|event| matches!(event, ProviderEvent::Completed(_)))
            .count(),
        1
    );

    // Non-benign cases must NOT retry (1 request each):
    // 1) done_reason == "length"
    // 2) eval_count > 1
    // 3) whitespace-only delta already emitted downstream
    for body in [
        "{\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"done\":true,\"done_reason\":\"length\",\"eval_count\":0}\n",
        "{\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"done\":true,\"done_reason\":\"stop\",\"eval_count\":5}\n",
        "{\"message\":{\"role\":\"assistant\",\"content\":\"   \"},\"done\":true,\"done_reason\":\"stop\",\"eval_count\":1}\n",
    ] {
        let single_broker = Arc::new(ScriptedRetryBroker::default());
        single_broker.push_http(200, &[], vec![Ok(body.as_bytes().to_vec())]);
        let single_provider = OllamaChatProvider::new(
            cfg.clone(),
            Arc::clone(&single_broker) as Arc<dyn HttpCredentialBroker>,
        )
        .unwrap();
        let (tx_single, _rx_single) = mpsc::channel(16);
        let _turn = single_provider
            .stream_turn_typed(simple_user_plan("no empty retry"), tx_single)
            .await
            .unwrap();
        assert_eq!(single_broker.attempt_count(), 1, "body={body}");
    }
}

// ============================================================================
// Native Multimodal `ImageRef` Wire Encoding & Fail-Closed Guards
// ============================================================================

#[tokio::test]
async fn multimodal_user_images_encode_as_ollama_raw_base64_array_over_http() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");

    let captured = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
    let captured_srv = Arc::clone(&captured);

    let server = tokio::spawn(async move {
        for _ in 0..2 {
            let (mut socket, _) = listener.accept().await.unwrap();
            let req = read_http_request(&mut socket).await;
            captured_srv.lock().unwrap().push(req);
            write_http_response(
                &mut socket,
                "200 OK",
                &[],
                "{\"message\":{\"role\":\"assistant\",\"content\":\"Two raster images observed.\"},\"done\":true,\"done_reason\":\"stop\"}\n",
            )
            .await;
        }
    });

    let png_bytes = b"\x89PNG\r\n\x1a\nfake-png-bytes".to_vec();
    let png_digest = ContentDigest::sha256_of(&png_bytes);
    let png_ref = BlobRef::from_sha256_digest(&png_digest);

    let jpeg_bytes = b"\xff\xd8\xff\xe0fake-jpeg-bytes".to_vec();
    let jpeg_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&jpeg_bytes));

    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(png_ref.clone(), png_bytes.clone());
    resolver.insert(jpeg_ref.clone(), jpeg_bytes.clone());

    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    let cfg = OllamaChatConfig::new(
        Some(&base_url),
        "qwen2.5vl:7b",
        ProviderAccountAffinity::new("acct-vision").unwrap(),
    )
    .with_supports_vision(true);
    let provider = OllamaChatProvider::new(cfg, broker)
        .unwrap()
        .with_image_resolver(Arc::new(resolver));

    // Request 1: Multimodal user turn with text + 2 images.
    let multimodal_plan = make_plan(
        1,
        "qwen2.5vl:7b",
        vec![user_message(
            1,
            vec![
                ContentBlock::Text {
                    text: "Compare these two diagrams".to_owned(),
                },
                ContentBlock::ImageRef {
                    blob_ref: png_ref,
                    media_type: "image/png".to_owned(),
                },
                ContentBlock::ImageRef {
                    blob_ref: jpeg_ref,
                    media_type: " IMAGE/JPEG ; charset=binary ".to_owned(),
                },
            ],
        )],
    );
    let (tx_multi, _rx_multi) = mpsc::channel(16);
    let turn = Provider::stream_turn(&provider, multimodal_plan, tx_multi)
        .await
        .unwrap();
    assert_eq!(turn.finish_reason, ProviderFinishReason::Stop);

    // Request 2: Text-only user turn omits `images`.
    let (tx_text, _rx_text) = mpsc::channel(16);
    let _plain = Provider::stream_turn(&provider, simple_user_plan("Plain text only"), tx_text)
        .await
        .unwrap();
    server.await.unwrap();

    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 2);

    let body_multi: Value = serde_json::from_slice(&reqs[0].body).unwrap();
    let user_msg = &body_multi["messages"][0];
    assert_eq!(user_msg["role"], "user");
    assert_eq!(user_msg["content"], "Compare these two diagrams");
    let images = user_msg["images"]
        .as_array()
        .expect("multimodal user message must include `images` array");
    assert_eq!(images.len(), 2);
    let expected_png_b64 = encode_base64(&png_bytes);
    let expected_jpeg_b64 = encode_base64(&jpeg_bytes);
    assert_eq!(images[0], Value::String(expected_png_b64));
    assert_eq!(images[1], Value::String(expected_jpeg_b64));
    // Ollama requires raw base64 without data URI prefixes.
    assert!(!images[0].as_str().unwrap().starts_with("data:"));
    assert!(!images[1].as_str().unwrap().starts_with("data:"));

    let body_plain: Value = serde_json::from_slice(&reqs[1].body).unwrap();
    assert!(body_plain["messages"][0].get("images").is_none());
}

#[tokio::test]
async fn multimodal_image_encoding_degrades_unavailable_and_rejects_tampered_digests() {
    let cfg = OllamaChatConfig::new(
        None,
        "qwen2.5vl:7b",
        ProviderAccountAffinity::new("acct-vision-errors").unwrap(),
    );

    let image_plan = |blob_ref: BlobRef, media_type: &str| {
        make_plan(
            1,
            "qwen2.5vl:7b",
            vec![user_message(
                1,
                vec![ContentBlock::ImageRef {
                    blob_ref,
                    media_type: media_type.to_owned(),
                }],
            )],
        )
    };

    // 1. Disallowed/legacy MIME types degrade to placeholder text without calling the resolver.
    let too_large_stub = Arc::new(StubTooLargeResolver {
        reported_bytes: MAX_INLINE_IMAGE_BYTES + 1,
        calls: AtomicUsize::new(0),
    });
    for bad_mime in [
        "image/svg+xml",
        "text/html",
        "application/octet-stream",
        "application/pdf",
        "image/png\r\nX-Injected: 1",
    ] {
        let bad_ref = BlobRef::new("blob:bad-mime").unwrap();
        let plan = image_plan(bad_ref.clone(), bad_mime);
        let opts = EncodeOptions::new().with_image_resolver(too_large_stub.as_ref());
        let encoded = encode_ollama_chat_request_with_options(&cfg, &plan, &opts).unwrap();
        assert_eq!(
            encoded.body["messages"][0]["content"],
            format!("[image_ref: {bad_mime} {bad_ref}]")
        );
        assert!(encoded.body["messages"][0].get("images").is_none());
    }
    assert_eq!(
        too_large_stub.calls.load(Ordering::SeqCst),
        0,
        "resolver must not be consulted for disallowed MIME types"
    );

    // 2. Oversized image payload reported by resolver degrades to placeholder text.
    let oversized_ref = BlobRef::new("blob:oversized").unwrap();
    let oversized_plan = image_plan(oversized_ref.clone(), "image/png");
    let oversized_opts = EncodeOptions::new().with_image_resolver(too_large_stub.as_ref());
    let oversized_encoded =
        encode_ollama_chat_request_with_options(&cfg, &oversized_plan, &oversized_opts).unwrap();
    assert_eq!(
        oversized_encoded.body["messages"][0]["content"],
        format!("[image_ref: image/png {oversized_ref}]")
    );
    assert!(
        oversized_encoded.body["messages"][0]
            .get("images")
            .is_none()
    );

    // 3. Oversized (> 20 MiB), empty, and missing payloads degrade to placeholder text;
    //    so do refs that are not content-addressed. SHA-256 digest mismatches stay fail-closed.
    let mut mem_resolver = InMemoryImagePayloadResolver::new();
    let big_ref = BlobRef::new("blob:twenty-mib-plus-one").unwrap();
    mem_resolver.insert(big_ref.clone(), vec![0xAA; MAX_INLINE_IMAGE_BYTES + 1]);
    let empty_ref = BlobRef::new("blob:empty-img").unwrap();
    mem_resolver.insert(empty_ref.clone(), Vec::new());
    let unhashed_ref = BlobRef::new("blob:unhashed-legacy").unwrap();
    mem_resolver.insert(unhashed_ref.clone(), b"valid-png-bytes".to_vec());
    let wrong_digest = ContentDigest::sha256_of(b"expected-bytes");
    let corrupt_ref = BlobRef::new(format!("blob:{wrong_digest}")).unwrap();
    mem_resolver.insert(corrupt_ref.clone(), b"tampered-bytes".to_vec());

    let mem_opts = EncodeOptions::new().with_image_resolver(&mem_resolver);
    let big_encoded = encode_ollama_chat_request_with_options(
        &cfg,
        &image_plan(big_ref.clone(), "image/webp"),
        &mem_opts,
    )
    .unwrap();
    assert_eq!(
        big_encoded.body["messages"][0]["content"],
        format!("[image_ref: image/webp {big_ref}]")
    );

    let empty_encoded = encode_ollama_chat_request_with_options(
        &cfg,
        &image_plan(empty_ref.clone(), "image/png"),
        &mem_opts,
    )
    .unwrap();
    assert_eq!(
        empty_encoded.body["messages"][0]["content"],
        format!("[image_ref: image/png {empty_ref}]")
    );

    let missing_ref = BlobRef::new("blob:absent-img").unwrap();
    let missing_encoded = encode_ollama_chat_request_with_options(
        &cfg,
        &image_plan(missing_ref.clone(), "image/gif"),
        &mem_opts,
    )
    .unwrap();
    assert_eq!(
        missing_encoded.body["messages"][0]["content"],
        format!("[image_ref: image/gif {missing_ref}]")
    );

    let unhashed_encoded = encode_ollama_chat_request_with_options(
        &cfg,
        &image_plan(unhashed_ref.clone(), "image/png"),
        &mem_opts,
    )
    .unwrap();
    assert_eq!(
        unhashed_encoded.body["messages"][0]["content"],
        format!("[image_ref: image/png {unhashed_ref}]")
    );

    assert!(matches!(
        encode_ollama_chat_request_with_options(
            &cfg,
            &image_plan(corrupt_ref, "image/png"),
            &mem_opts
        ),
        Err(OllamaError::ImageEncode(ImageEncodeError::DigestMismatch(
            _
        )))
    ));
}

#[test]
fn one_request_has_at_most_twenty_images_and_the_newest_are_sent() {
    let bytes = b"\x89PNG\r\n\x1a\ncount".to_vec();
    let blob_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&bytes));
    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(blob_ref.clone(), bytes);

    let image = ContentBlock::ImageRef {
        blob_ref: blob_ref.clone(),
        media_type: "image/png".to_owned(),
    };
    let mut tool_message = user_message(
        2,
        vec![ContentBlock::ToolResult(ToolResultBlock {
            logical_call_id: LogicalCallId::new(1),
            provider_call_id: None,
            provider_item_id: None,
            tool_name: "screenshots".to_owned(),
            outcome: ToolOutcome::Completed {
                output: ToolOutput {
                    content_blocks: vec![image.clone(); 19],
                    details_json: Value::Null,
                    is_error: false,
                    artifacts: Vec::new(),
                },
            },
        })],
    );
    tool_message.role = MessageRole::Tool;
    let messages = vec![user_message(1, vec![image.clone(), image]), tool_message];

    let config = OllamaChatConfig::new(
        None,
        "qwen2.5vl:7b",
        ProviderAccountAffinity::new("acct-image-count").unwrap(),
    );
    let encoded = encode_ollama_chat_request_with_options(
        &config,
        &make_plan(1, "qwen2.5vl:7b", messages),
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .unwrap();

    let user = &encoded.body["messages"][0];
    assert_eq!(user["images"].as_array().unwrap().len(), 1);
    assert_eq!(
        user["content"],
        format!("[image_ref: image/png {blob_ref}]")
    );
    let tool = &encoded.body["messages"][1];
    assert_eq!(tool["images"].as_array().unwrap().len(), 19);
}

#[test]
fn the_images_of_one_request_have_a_total_size_limit() {
    let small = b"\x89PNG\r\n\x1a\nsmall".to_vec();
    let middle = vec![0x44u8; 12 * 1024 * 1024];
    let newest = vec![0x55u8; 12 * 1024 * 1024];
    let mut resolver = InMemoryImagePayloadResolver::new();
    let [small_ref, middle_ref, newest_ref] = [&small, &middle, &newest].map(|bytes| {
        let blob_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(bytes));
        resolver.insert(blob_ref.clone(), bytes.clone());
        blob_ref
    });
    let images = [&small_ref, &middle_ref, &newest_ref]
        .map(|blob_ref| ContentBlock::ImageRef {
            blob_ref: blob_ref.clone(),
            media_type: "image/png".to_owned(),
        })
        .to_vec();

    let config = OllamaChatConfig::new(
        None,
        "qwen2.5vl:7b",
        ProviderAccountAffinity::new("acct-image-size").unwrap(),
    );
    let encoded = encode_ollama_chat_request_with_options(
        &config,
        &make_plan(1, "qwen2.5vl:7b", vec![user_message(1, images)]),
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .unwrap();

    let message = &encoded.body["messages"][0];
    assert_eq!(
        message["content"],
        format!("[image_ref: image/png {middle_ref}]")
    );
    let sent = message["images"].as_array().unwrap();
    assert_eq!(sent.len(), 2);
    assert!(sent[0] == encode_base64(&small) && sent[1] == encode_base64(&newest));
}

#[tokio::test]
async fn unconfigured_resolver_and_non_vision_model_emit_image_placeholders() {
    let png_bytes = b"\x89PNG\r\n\x1a\nplaceholder-test".to_vec();
    let png_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&png_bytes));
    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(png_ref.clone(), png_bytes);

    let cfg = OllamaChatConfig::new(
        None,
        "qwen3:32b",
        ProviderAccountAffinity::new("acct-vision-fallback").unwrap(),
    );
    let plan = make_plan(
        1,
        "qwen3:32b",
        vec![user_message(
            1,
            vec![ContentBlock::ImageRef {
                blob_ref: png_ref.clone(),
                media_type: "image/png".to_owned(),
            }],
        )],
    );

    // 1. Provider without ImagePayloadResolver emits placeholder text.
    let broker = Arc::new(ScriptedRetryBroker::default());
    broker.push_http(
        200,
        &[],
        vec![Ok(
            b"{\"message\":{\"role\":\"assistant\",\"content\":\"Saw placeholder\"},\"done\":true,\"done_reason\":\"stop\"}\n"
                .to_vec(),
        )],
    );
    let provider_no_resolver = OllamaChatProvider::new(
        cfg.clone(),
        Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>,
    )
    .unwrap();
    let encoded_fallback =
        encode_ollama_chat_request_with_options(&cfg, &plan, &EncodeOptions::new()).unwrap();
    assert_eq!(
        encoded_fallback.body["messages"][0]["content"],
        format!("[image_ref: image/png {png_ref}]")
    );
    assert!(encoded_fallback.body["messages"][0].get("images").is_none());

    let (tx_unres, _rx_unres) = mpsc::channel(8);
    let fallback_turn = provider_no_resolver
        .stream_turn_typed(plan.clone(), tx_unres)
        .await
        .unwrap();
    assert_eq!(fallback_turn.finish_reason, ProviderFinishReason::Stop);
    assert_eq!(broker.attempt_count(), 1);

    // 2. Text-only model configured with `with_supports_vision(false)` skips resolver and emits
    //    placeholder text even when an ImagePayloadResolver is attached.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let captured_body = Arc::new(Mutex::new(Vec::<u8>::new()));
    let captured_srv = Arc::clone(&captured_body);
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let req = read_http_request(&mut socket).await;
        *captured_srv.lock().unwrap() = req.body;
        write_http_response(
            &mut socket,
            "200 OK",
            &[],
            "{\"message\":{\"role\":\"assistant\",\"content\":\"Text-only ok\"},\"done\":true,\"done_reason\":\"stop\"}\n",
        )
        .await;
    });
    let text_only_cfg = OllamaChatConfig::new(
        Some(&format!("http://{addr}")),
        "qwen3:32b",
        ProviderAccountAffinity::new("acct-text-only").unwrap(),
    )
    .with_supports_vision(false);
    let http_broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    let text_only_provider = OllamaChatProvider::new(text_only_cfg, http_broker)
        .unwrap()
        .with_image_resolver(Arc::new(resolver));
    let (tx_txt, _rx_txt) = mpsc::channel(8);
    text_only_provider
        .stream_turn_typed(plan, tx_txt)
        .await
        .unwrap();
    server.await.unwrap();

    let wire: Value = serde_json::from_slice(&captured_body.lock().unwrap()).unwrap();
    assert_eq!(
        wire["messages"][0]["content"],
        format!("[image_ref: image/png {png_ref}]")
    );
    assert!(wire["messages"][0].get("images").is_none());
}

#[test]
fn the_encoder_sends_no_images_to_a_model_without_vision() {
    let png_bytes = b"\x89PNG\r\n\x1a\ntext-only".to_vec();
    let png_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&png_bytes));
    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(png_ref.clone(), png_bytes);

    let config = OllamaChatConfig::new(
        None,
        "qwen3:32b",
        ProviderAccountAffinity::new("acct-encoder-vision").unwrap(),
    )
    .with_supports_vision(false);
    let image = ContentBlock::ImageRef {
        blob_ref: png_ref.clone(),
        media_type: "image/png".to_owned(),
    };
    let encoded = encode_ollama_chat_request_with_options(
        &config,
        &make_plan(1, "qwen3:32b", vec![user_message(1, vec![image])]),
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .unwrap();

    let message = &encoded.body["messages"][0];
    assert_eq!(
        message["content"],
        format!("[image_ref: image/png {png_ref}]")
    );
    assert!(message.get("images").is_none());
}

#[tokio::test]
async fn multimodal_tool_result_images_and_user_artifacts_encode_natively_with_fallback() {
    let png_bytes = b"\x89PNG\r\n\x1a\ntool-screenshot".to_vec();
    let png_digest = ContentDigest::sha256_of(&png_bytes);
    let png_ref = BlobRef::from_sha256_digest(&png_digest);
    let artifact_ref = BlobRef::new("blob:report-log").unwrap();

    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(png_ref.clone(), png_bytes.clone());

    let call_id = LogicalCallId::new(1);
    let plan = make_plan(
        2,
        "qwen2.5vl:7b",
        vec![
            user_message(
                1,
                vec![
                    ContentBlock::Text {
                        text: "Inspect screenshot".to_owned(),
                    },
                    ContentBlock::ArtifactRef {
                        blob_ref: artifact_ref,
                        media_type: "text/plain".to_owned(),
                        label: Some("trace".to_owned()),
                    },
                ],
            ),
            CanonicalMessage {
                entry_id: 2,
                parent_entry_id: Some(1),
                turn_id: TurnId::new(1),
                role: MessageRole::Assistant,
                content: vec![ContentBlock::ToolCall(ToolCallSpec {
                    logical_call_id: call_id,
                    provider_call_id: None,
                    provider_item_id: None,
                    execution_owner: ExecutionOwner::Host,
                    tool_name: "read_file".to_owned(),
                    arguments_json: json!({ "path": "ui.png" }),
                })],
                created_at_unix_ms: 1_750_000_000_002,
                injection_receipts: Vec::new(),
            },
            CanonicalMessage {
                entry_id: 3,
                parent_entry_id: Some(2),
                turn_id: TurnId::new(2),
                role: MessageRole::Tool,
                content: vec![ContentBlock::ToolResult(ToolResultBlock {
                    logical_call_id: call_id,
                    provider_call_id: None,
                    provider_item_id: None,
                    tool_name: "read_file".to_owned(),
                    outcome: ToolOutcome::Completed {
                        output: ToolOutput {
                            content_blocks: vec![
                                ContentBlock::Text {
                                    text: "Read ui.png (image/png)".to_owned(),
                                },
                                ContentBlock::ImageRef {
                                    blob_ref: png_ref.clone(),
                                    media_type: "image/png".to_owned(),
                                },
                            ],
                            details_json: Value::Null,
                            is_error: false,
                            artifacts: Vec::new(),
                        },
                    },
                })],
                created_at_unix_ms: 1_750_000_000_003,
                injection_receipts: Vec::new(),
            },
        ],
    );

    let cfg = OllamaChatConfig::new(
        None,
        "qwen2.5vl:7b",
        ProviderAccountAffinity::new("acct-tool-img").unwrap(),
    );

    // With resolver: user ArtifactRef renders text and tool message carries native `images`.
    let with_res = encode_ollama_chat_request_with_options(
        &cfg,
        &plan,
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .unwrap();
    assert_eq!(
        with_res.body["messages"][0]["content"],
        "Inspect screenshot\n[trace: text/plain (blob:report-log)]"
    );
    let tool_msg = &with_res.body["messages"][2];
    assert_eq!(tool_msg["role"], "tool");
    assert_eq!(tool_msg["tool_name"], "read_file");
    assert_eq!(tool_msg["content"], "Read ui.png (image/png)");
    assert_eq!(tool_msg["images"], json!([encode_base64(&png_bytes)]));

    // Without resolver: tool message degrades to placeholder text and omits `images`.
    let without_res =
        encode_ollama_chat_request_with_options(&cfg, &plan, &EncodeOptions::new()).unwrap();
    let fallback_tool = &without_res.body["messages"][2];
    assert_eq!(fallback_tool["role"], "tool");
    assert!(fallback_tool.get("images").is_none());
    assert_eq!(
        fallback_tool["content"],
        format!("Read ui.png (image/png)\n[image_ref: image/png {png_ref}]")
    );

    // Unsupported MIME in tool result degrades to placeholder text and omits `images`.
    let mut bad_plan = plan.clone();
    bad_plan.messages[2].content = vec![ContentBlock::ToolResult(ToolResultBlock {
        logical_call_id: call_id,
        provider_call_id: None,
        provider_item_id: None,
        tool_name: "read_file".to_owned(),
        outcome: ToolOutcome::Completed {
            output: ToolOutput {
                content_blocks: vec![ContentBlock::ImageRef {
                    blob_ref: png_ref.clone(),
                    media_type: "image/svg+xml".to_owned(),
                }],
                details_json: Value::Null,
                is_error: false,
                artifacts: Vec::new(),
            },
        },
    })];
    let degraded = encode_ollama_chat_request_with_options(
        &cfg,
        &bad_plan,
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .expect("unsupported MIME in tool result should degrade to placeholder");
    let degraded_tool = &degraded.body["messages"][2];
    assert!(degraded_tool.get("images").is_none());
    assert_eq!(
        degraded_tool["content"],
        format!("[image_ref: image/svg+xml {png_ref}]")
    );

    // Tampered digest in tool result still fails closed even with a resolver attached.
    let mut tampered_resolver = InMemoryImagePayloadResolver::default();
    tampered_resolver.insert(png_ref.clone(), b"corrupted-bytes".to_vec());
    let err = encode_ollama_chat_request_with_options(
        &cfg,
        &plan,
        &EncodeOptions::new().with_image_resolver(&tampered_resolver),
    )
    .unwrap_err();
    assert!(matches!(
        err,
        OllamaError::ImageEncode(ImageEncodeError::DigestMismatch { .. })
    ));
}

#[test]
fn projection_constraints_uses_shared_token_estimator_including_tools_and_tool_results() {
    let broker = Arc::new(ScriptedRetryBroker::default());
    let cfg = OllamaChatConfig::new(
        None,
        "qwen3:32b",
        ProviderAccountAffinity::new("acct-tokens").unwrap(),
    )
    .with_system_override("Follow instructions strictly.")
    .with_strip_thinking_history(true);
    let provider =
        OllamaChatProvider::new(cfg.clone(), broker as Arc<dyn HttpCredentialBroker>).unwrap();

    let call_id = LogicalCallId::new(1);
    let mut plan = make_plan(
        1,
        "qwen3:32b",
        vec![
            user_message(
                1,
                vec![ContentBlock::Text {
                    text: "Run tool".to_owned(),
                }],
            ),
            CanonicalMessage {
                entry_id: 2,
                parent_entry_id: Some(1),
                turn_id: TurnId::new(1),
                role: MessageRole::Tool,
                content: vec![ContentBlock::ToolResult(ToolResultBlock {
                    logical_call_id: call_id,
                    provider_call_id: None,
                    provider_item_id: None,
                    tool_name: "read_file".to_owned(),
                    outcome: ToolOutcome::Completed {
                        output: ToolOutput {
                            content_blocks: vec![ContentBlock::Text {
                                text: "x".repeat(400),
                            }],
                            details_json: Value::Null,
                            is_error: false,
                            artifacts: Vec::new(),
                        },
                    },
                })],
                created_at_unix_ms: 1_750_000_000_002,
                injection_receipts: Vec::new(),
            },
        ],
    );
    plan.tools.push(ToolDescriptor {
        tool_id: "read_file".to_owned(),
        description: "Read a workspace file".to_owned(),
        input_schema_json: json!({
            "type": "object",
            "properties": { "path": { "type": "string" } },
            "required": ["path"]
        }),
        scheduling_class: oms_contracts::SchedulingClass::Read,
        conflict_footprint: None,
        approval_severity: oms_contracts::ApprovalSeverity::Low,
        speculation_class: oms_contracts::SpeculationClass::None,
        mount_mode: oms_contracts::MountMode::TopLevel,
        required_capabilities: Vec::new(),
    });

    let constraints = provider.compute_projection_constraints(&plan);
    assert_eq!(
        constraints.estimated_input_cost,
        estimate_plan_tokens(
            &plan,
            cfg.system_override.as_deref(),
            !cfg.strip_thinking_history,
        )
    );
}

// ============================================================================
// `ModelRequestOptions` Support over Mock HTTP Server
// ============================================================================

#[tokio::test]
async fn stream_turn_with_options_encodes_sampling_params_and_omits_cache_retention_over_http() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");

    let captured = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
    let captured_srv = Arc::clone(&captured);

    let server = tokio::spawn(async move {
        for _ in 0..4 {
            let (mut socket, _) = listener.accept().await.unwrap();
            let req = read_http_request(&mut socket).await;
            captured_srv.lock().unwrap().push(req);
            write_http_response(
                &mut socket,
                "200 OK",
                &[],
                "{\"message\":{\"role\":\"assistant\",\"content\":\"Options honored\"},\"done\":true,\"done_reason\":\"stop\"}\n",
            )
            .await;
        }
    });

    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    let cfg = OllamaChatConfig::new(
        Some(&base_url),
        "qwen3:32b",
        ProviderAccountAffinity::new("acct-options").unwrap(),
    )
    .with_num_ctx(32_768)
    .with_temperature(0.9)
    .with_stop_sequences(vec!["CFG_STOP".to_owned()]);
    let provider = OllamaChatProvider::new(cfg, broker).unwrap();

    // Request 1: Full SamplingParams + CacheRetention::Persistent + ServiceTier::Fast + ModelRole.
    let full_sampling = SamplingParams::new()
        .with_temperature(0.15)
        .unwrap()
        .with_top_p(0.85)
        .unwrap()
        .with_top_k(40)
        .unwrap()
        .with_max_output_tokens(1024)
        .unwrap()
        .with_stop_sequences(vec!["END".to_owned(), "\n\n".to_owned()])
        .unwrap();
    let full_opts = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Fast)
        .with_cache_retention(CacheRetention::Persistent)
        .with_model_role(ModelRole::Plan)
        .with_sampling(full_sampling)
        .unwrap();
    let envelope = simple_user_plan("full options").with_options(full_opts);

    let (tx_full, _rx_full) = mpsc::channel(16);
    let _turn_full = Provider::stream_turn_with_options(&provider, envelope, tx_full)
        .await
        .unwrap();

    // Request 2: Partial SamplingParams (only top_p) + CacheRetention::Ephemeral preserves config defaults.
    let partial_opts = ModelRequestOptions::new()
        .with_cache_retention(CacheRetention::Ephemeral)
        .with_service_tier(ServiceTier::Slow)
        .with_sampling(SamplingParams::new().with_top_p(0.5).unwrap())
        .unwrap();
    let (tx_partial, _rx_partial) = mpsc::channel(16);
    let _turn_partial = Provider::stream_turn_with_options(
        &provider,
        simple_user_plan("partial options").with_options(partial_opts),
        tx_partial,
    )
    .await
    .unwrap();

    // Request 3: Default options omit keep_alive and preserve config options.
    let (tx_default, _rx_default) = mpsc::channel(16);
    let _turn_default = Provider::stream_turn_with_options(
        &provider,
        simple_user_plan("default options").with_options(ModelRequestOptions::default()),
        tx_default,
    )
    .await
    .unwrap();

    // Request 4: Backwards-compatible `Provider::stream_turn` matches Request 3 wire shape.
    let (tx_compat, _rx_compat) = mpsc::channel(16);
    let _turn_compat =
        Provider::stream_turn(&provider, simple_user_plan("default options"), tx_compat)
            .await
            .unwrap();

    server.await.unwrap();

    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 4);

    let body_full: Value = serde_json::from_slice(&reqs[0].body).unwrap();
    assert_eq!(body_full["options"]["num_ctx"], 32_768);
    assert_eq!(body_full["truncate"], false);
    assert_eq!(body_full["options"]["temperature"], 0.15);
    assert_eq!(body_full["options"]["top_p"], 0.85);
    assert_eq!(body_full["options"]["top_k"], 40);
    assert_eq!(body_full["options"]["num_predict"], 1024);
    assert_eq!(body_full["options"]["stop"], json!(["END", "\n\n"]));
    assert!(body_full.get("keep_alive").is_none());
    assert!(body_full.get("service_tier").is_none());

    let body_partial: Value = serde_json::from_slice(&reqs[1].body).unwrap();
    assert_eq!(body_partial["options"]["num_ctx"], 32_768);
    assert_eq!(body_partial["options"]["temperature"], 0.9);
    assert_eq!(body_partial["options"]["top_p"], 0.5);
    assert_eq!(body_partial["options"]["stop"], json!(["CFG_STOP"]));
    assert!(body_partial.get("keep_alive").is_none());
    assert!(body_partial.get("service_tier").is_none());

    let body_default: Value = serde_json::from_slice(&reqs[2].body).unwrap();
    let body_compat: Value = serde_json::from_slice(&reqs[3].body).unwrap();
    assert!(body_default.get("keep_alive").is_none());
    assert_eq!(body_default, body_compat);
}

#[test]
fn config_retry_policy_explicit_keep_alive_and_legacy_serde_compatibility() {
    let cfg = OllamaChatConfig::new(
        None,
        "qwen3:32b",
        ProviderAccountAffinity::new("acct-serde").unwrap(),
    )
    .with_top_p(0.92)
    .with_top_k(50)
    .with_stop_sequences(vec!["STOP".to_owned()])
    .with_keep_alive("30m")
    .with_retry_policy(
        RetryPolicy::default()
            .with_max_attempts(5)
            .with_base_delay(Duration::from_millis(250))
            .with_empty_completion_retries(1),
    );
    let encoded_req = encode_ollama_chat_request_with_options(
        &cfg,
        &simple_user_plan("hi"),
        &EncodeOptions::new(),
    )
    .unwrap();
    assert_eq!(encoded_req.body["keep_alive"], "30m");

    let encoded = serde_json::to_string(&cfg).unwrap();
    let decoded: OllamaChatConfig = serde_json::from_str(&encoded).unwrap();
    assert_eq!(decoded, cfg);

    // Deserializing a legacy JSON config without `retry_policy`, `keep_alive`, or `options.stop`
    // defaults cleanly.
    let mut legacy_val: Value = serde_json::to_value(&cfg).unwrap();
    legacy_val.as_object_mut().unwrap().remove("retry_policy");
    legacy_val.as_object_mut().unwrap().remove("keep_alive");
    legacy_val["options"]
        .as_object_mut()
        .unwrap()
        .remove("stop");
    let legacy_decoded: OllamaChatConfig = serde_json::from_value(legacy_val).unwrap();
    assert_eq!(legacy_decoded.retry_policy, RetryPolicy::default());
    assert_eq!(legacy_decoded.keep_alive, None);
    assert_eq!(legacy_decoded.supports_vision, None);
    assert_eq!(legacy_decoded.options.stop, Vec::<String>::new());

    // Valid unit durations (including negative keep-forever like "-1m") and "0" pass validation;
    // bare unitless integers like "-1" or "3600" fail.
    for valid in [
        "0", "5m", "30s", "1h30m", "24h", "500ms", "-1m", "-5s", "+1m",
    ] {
        assert!(
            cfg.clone().with_keep_alive(valid).validate().is_ok(),
            "expected keep_alive `{valid}` to pass validation"
        );
    }
    for invalid in ["", "   ", "-", "+", "+-1m", "-1", "3600", "5d"] {
        assert!(
            matches!(
                cfg.clone().with_keep_alive(invalid).validate(),
                Err(OllamaError::InvalidConfig(_))
            ),
            "expected keep_alive `{invalid}` to fail validation"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn http_errors_convert_to_structured_sdk_provider_rejected_and_scope_500_retries_to_cloud() {
    let fast_policy = RetryPolicy::default()
        .with_max_attempts(2)
        .with_base_delay(Duration::from_millis(5));

    // 1. 429 with Retry-After -> SdkError::ProviderRejected { retryable: true, retry_after: Some(7s) }.
    let broker_429 = Arc::new(ScriptedRetryBroker::default());
    broker_429.push_http(
        429,
        &[("Retry-After", "7")],
        vec![Ok(b"{\"error\":\"too many requests\"}".to_vec())],
    );
    let prov_429 = OllamaChatProvider::new(
        OllamaChatConfig::new(
            None,
            "qwen3:32b",
            ProviderAccountAffinity::new("acct-pr-429").unwrap(),
        )
        .with_retry_policy(RetryPolicy::no_retry()),
        Arc::clone(&broker_429) as Arc<dyn HttpCredentialBroker>,
    )
    .unwrap();
    let (tx1, _rx1) = mpsc::channel(4);
    let err1 = Provider::stream_turn(&prov_429, simple_user_plan("429"), tx1)
        .await
        .expect_err("429 must return ProviderRejected");
    assert!(matches!(
        err1,
        SdkError::ProviderRejected {
            status: 429,
            retryable: true,
            retry_after: Some(delay),
            context_overflow: false,
            ..
        } if delay == Duration::from_secs(7)
    ));

    // 2. Exhausted 503 -> SdkError::ProviderRejected { status: 503, retryable: true }.
    let broker_503 = Arc::new(ScriptedRetryBroker::default());
    broker_503.push_http(503, &[], vec![Ok(b"{\"error\":\"queue full\"}".to_vec())]);
    broker_503.push_http(503, &[], vec![Ok(b"{\"error\":\"queue full\"}".to_vec())]);
    let prov_503 = OllamaChatProvider::new(
        OllamaChatConfig::new(
            None,
            "qwen3:32b",
            ProviderAccountAffinity::new("acct-pr-503").unwrap(),
        )
        .with_retry_policy(fast_policy),
        Arc::clone(&broker_503) as Arc<dyn HttpCredentialBroker>,
    )
    .unwrap();
    let (tx2, _rx2) = mpsc::channel(4);
    let err2 = Provider::stream_turn(&prov_503, simple_user_plan("503"), tx2)
        .await
        .expect_err("503 must return ProviderRejected");
    assert_eq!(broker_503.attempt_count(), 2);
    assert!(matches!(
        err2,
        SdkError::ProviderRejected {
            status: 503,
            retryable: true,
            retry_after: None,
            context_overflow: false,
            ..
        }
    ));

    // 3. Real Ollama HTTP 400 context overflow messages -> SdkError::ProviderRejected { context_overflow: true }.
    for overflow_body in [
        r#"{"error":"request (3061 tokens) exceeds the available context size (2048 tokens), try increasing it"}"#,
        r#"{"error":"the input length exceeds the context length"}"#,
    ] {
        let broker_400 = Arc::new(ScriptedRetryBroker::default());
        broker_400.push_http(400, &[], vec![Ok(overflow_body.as_bytes().to_vec())]);
        let prov_400 = OllamaChatProvider::new(
            OllamaChatConfig::new(
                None,
                "qwen3:32b",
                ProviderAccountAffinity::new("acct-pr-400").unwrap(),
            )
            .with_retry_policy(fast_policy),
            Arc::clone(&broker_400) as Arc<dyn HttpCredentialBroker>,
        )
        .unwrap();
        let (tx3, _rx3) = mpsc::channel(4);
        let err3 = Provider::stream_turn(&prov_400, simple_user_plan("400 overflow"), tx3)
            .await
            .expect_err("400 overflow must return ProviderRejected");
        assert_eq!(broker_400.attempt_count(), 1);
        assert!(
            matches!(
                err3,
                SdkError::ProviderRejected {
                    status: 400,
                    retryable: false,
                    retry_after: None,
                    context_overflow: true,
                    ..
                }
            ),
            "expected context_overflow=true for Ollama 400 `{overflow_body}`, got {err3:?}"
        );
    }

    // 4. LAN self-hosted HTTP 500 (non-loopback, non-ollama.com) fails immediately with retryable: false.
    let broker_lan = Arc::new(ScriptedRetryBroker::default());
    broker_lan.push_http(
        500,
        &[],
        vec![Ok(b"{\"error\":\"llama runner terminated\"}".to_vec())],
    );
    broker_lan.push_http(
        200,
        &[],
        vec![Ok(
            b"{\"message\":{\"role\":\"assistant\",\"content\":\"never\"},\"done\":true}\n"
                .to_vec(),
        )],
    );
    let prov_lan = OllamaChatProvider::new(
        OllamaChatConfig::new(
            Some("http://192.168.1.5:11434"),
            "qwen3:32b",
            ProviderAccountAffinity::new("acct-lan-500").unwrap(),
        )
        .with_retry_policy(fast_policy),
        Arc::clone(&broker_lan) as Arc<dyn HttpCredentialBroker>,
    )
    .unwrap();
    let (tx4, _rx4) = mpsc::channel(4);
    let err4 = Provider::stream_turn(&prov_lan, simple_user_plan("lan 500"), tx4)
        .await
        .expect_err("LAN 500 must fail without retrying");
    assert_eq!(broker_lan.attempt_count(), 1);
    assert!(matches!(
        err4,
        SdkError::ProviderRejected {
            status: 500,
            retryable: false,
            retry_after: None,
            context_overflow: false,
            ..
        }
    ));

    // 5. Ollama Cloud (`https://ollama.com`) HTTP 500 retries cleanly and succeeds.
    let broker_cloud = Arc::new(ScriptedRetryBroker::default());
    broker_cloud.push_http(
        500,
        &[],
        vec![Ok(b"{\"error\":\"transient gateway failure\"}".to_vec())],
    );
    broker_cloud.push_http(
        200,
        &[],
        vec![Ok(
            b"{\"message\":{\"role\":\"assistant\",\"content\":\"Cloud recovered\"},\"done\":true,\"done_reason\":\"stop\"}\n"
                .to_vec(),
        )],
    );
    let prov_cloud = OllamaChatProvider::new(
        OllamaChatConfig::new(
            Some("https://ollama.com"),
            "qwen3:32b",
            ProviderAccountAffinity::new("acct-cloud-500").unwrap(),
        )
        .with_retry_policy(fast_policy),
        Arc::clone(&broker_cloud) as Arc<dyn HttpCredentialBroker>,
    )
    .unwrap();
    let (tx5, _rx5) = mpsc::channel(8);
    let ok_cloud = Provider::stream_turn(&prov_cloud, simple_user_plan("cloud 500"), tx5)
        .await
        .expect("https://ollama.com 500 must retry and recover");
    assert_eq!(broker_cloud.attempt_count(), 2);
    assert_eq!(
        ok_cloud.assistant_content,
        vec![ContentBlock::Text {
            text: "Cloud recovered".to_owned()
        }]
    );
}

#[tokio::test]
async fn request_acknowledged_emits_on_first_record_and_survives_mid_stream_disconnect_after_tool_call()
 {
    let broker = Arc::new(ScriptedRetryBroker::default());
    broker.push_http(
        200,
        &[],
        vec![
            Ok(
                b"{\"message\":{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"function\":{\"name\":\"read_file\",\"arguments\":{\"path\":\"Cargo.toml\"}}}]},\"done\":false}\n"
                    .to_vec(),
            ),
            Err(SdkError::connection_lost("socket dropped after tool_call record")),
        ],
    );
    let provider = OllamaChatProvider::new(
        OllamaChatConfig::new(
            None,
            "qwen3:32b",
            ProviderAccountAffinity::new("acct-ack-tool").unwrap(),
        )
        .with_retry_policy(RetryPolicy::no_retry()),
        Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>,
    )
    .unwrap();
    let (tx, rx) = mpsc::channel(16);
    let err = provider
        .stream_turn_typed(simple_user_plan("tool call then disconnect"), tx)
        .await
        .expect_err("mid-stream disconnect must fail");
    let events = drain_events(rx).await;

    assert!(matches!(
        err,
        OllamaError::Broker(SdkError::ConnectionLost(_))
    ));
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::RequestAcknowledged { .. }))
            .count(),
        1,
        "RequestAcknowledged must fire immediately on the first NDJSON record"
    );
}

#[tokio::test]
async fn dropped_event_receiver_interrupts_retry_backoff_immediately() {
    let attempt_started = Arc::new(Notify::new());
    let broker = Arc::new(ScriptedRetryBroker::with_notify(Arc::clone(
        &attempt_started,
    )));
    broker.push_http(
        429,
        &[("Retry-After", "30")],
        vec![Ok(b"{\"error\":\"rate limited\"}".to_vec())],
    );
    broker.push_http(
        200,
        &[],
        vec![Ok(
            b"{\"message\":{\"role\":\"assistant\",\"content\":\"Should not send\"},\"done\":true}\n"
                .to_vec(),
        )],
    );

    let cfg = OllamaChatConfig::new(
        None,
        "qwen3:32b",
        ProviderAccountAffinity::new("acct-drop-rx").unwrap(),
    )
    .with_retry_policy(
        RetryPolicy::default()
            .with_max_attempts(3)
            .with_base_delay(Duration::from_secs(10))
            .with_max_delay(Duration::from_secs(30)),
    );
    let provider =
        OllamaChatProvider::new(cfg, Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>).unwrap();

    let (tx, rx) = mpsc::channel(4);
    let wait_started = Arc::clone(&attempt_started);
    let drop_task = tokio::spawn(async move {
        wait_started.notified().await;
        drop(rx);
    });

    let started = Instant::now();
    let err = provider
        .stream_turn_typed(simple_user_plan("cancel during backoff"), tx)
        .await
        .expect_err("dropping event receiver during retry backoff must fail cleanly");
    drop_task.await.unwrap();

    assert_eq!(err, OllamaError::StreamReceiverClosed);
    assert_eq!(broker.attempt_count(), 1);
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "dropping receiver should interrupt 30s Retry-After sleep immediately, elapsed={:?}",
        started.elapsed()
    );
}

type BodyChunk = Result<Vec<u8>, SdkError>;

/// Broker whose response never ends, or never starts when `response` is `None`.
struct StalledBroker {
    response: Option<(u16, &'static [u8])>,
    started: Notify,
    open_bodies: Mutex<Vec<mpsc::Sender<BodyChunk>>>,
}

#[async_trait]
impl HttpCredentialBroker for StalledBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal(
            "streaming transport expected".to_owned(),
        ))
    }

    async fn execute_http_stream(
        &self,
        req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        self.started.notify_one();
        let Some((status, body)) = self.response else {
            return std::future::pending().await;
        };

        let (sender, chunks) = mpsc::channel(1);
        sender.try_send(Ok(body.to_vec())).unwrap();
        self.open_bodies.lock().unwrap().push(sender);
        Ok(HttpBrokerStreamResponse {
            status,
            headers: BTreeMap::new(),
            final_url: req.url,
            redirect_count: 0,
            chunks,
        })
    }
}

#[tokio::test]
async fn dropped_event_receiver_stops_a_running_request() {
    let first_line = b"{\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"done\":false}\n";
    for response in [
        None,
        Some((503, b"{\"error\":".as_slice())),
        Some((200, first_line.as_slice())),
    ] {
        let broker = Arc::new(StalledBroker {
            response,
            started: Notify::new(),
            open_bodies: Mutex::default(),
        });
        let provider = OllamaChatProvider::new(
            OllamaChatConfig::new(
                None,
                "qwen3:32b",
                ProviderAccountAffinity::new("acct-stalled").unwrap(),
            ),
            Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>,
        )
        .unwrap();

        let (tx, rx) = mpsc::channel(4);
        let turn = tokio::time::timeout(
            Duration::from_secs(5),
            provider.stream_turn_typed(simple_user_plan("cancel while waiting"), tx),
        );
        let cancel = async {
            broker.started.notified().await;
            drop(rx);
        };
        let (result, ()) = tokio::join!(turn, cancel);

        let error = result
            .expect("the turn must end when its receiver is dropped")
            .unwrap_err();
        assert_eq!(error, OllamaError::StreamReceiverClosed);
    }
}

fn capability_status_response(status: u16, body: Vec<u8>) -> HttpBrokerResponse {
    HttpBrokerResponse {
        status,
        headers: BTreeMap::new(),
        body,
        final_url: "http://127.0.0.1:11434/api/show".to_owned(),
        redirect_count: 0,
    }
}

fn capability_response(body: Vec<u8>) -> HttpBrokerResponse {
    capability_status_response(200, body)
}

fn capability_image_plan(turn_id: u64, model: &str, blob_ref: &BlobRef) -> ProviderRequestPlan {
    make_plan(
        turn_id,
        model,
        vec![user_message(
            turn_id,
            vec![ContentBlock::ImageRef {
                blob_ref: blob_ref.clone(),
                media_type: "image/png".to_owned(),
            }],
        )],
    )
}

async fn run_capability_image_turn(
    provider: &OllamaChatProvider,
    broker: &ScriptedRetryBroker,
    turn_id: u64,
    model: &str,
    blob_ref: &BlobRef,
) -> Value {
    let (tx, _rx) = mpsc::channel(8);
    provider
        .stream_turn_typed(capability_image_plan(turn_id, model, blob_ref), tx)
        .await
        .unwrap();
    let stream_requests = broker.stream_requests();
    serde_json::from_slice(&stream_requests.last().unwrap().body).unwrap()
}

async fn run_capability_probe_case(
    configured_model: &str,
    configured_support: Option<bool>,
    request_model: &str,
    probe: Result<HttpBrokerResponse, SdkError>,
) -> (Arc<ScriptedRetryBroker>, Value, BlobRef) {
    let bytes = b"\x89PNG\r\n\x1a\ncapability-probe".to_vec();
    let blob_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&bytes));
    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(blob_ref.clone(), bytes);

    let broker = Arc::new(ScriptedRetryBroker::default());
    broker.push_probe(probe);
    broker.push_http(
        200,
        &[],
        vec![Ok(
            b"{\"message\":{\"role\":\"assistant\",\"content\":\"ok\"},\"done\":true,\"done_reason\":\"stop\"}\n"
                .to_vec(),
        )],
    );
    let mut config = OllamaChatConfig::new(
        None,
        configured_model,
        ProviderAccountAffinity::new("acct-capability-probe").unwrap(),
    );
    if let Some(supports_vision) = configured_support {
        config = config.with_supports_vision(supports_vision);
    }
    let provider =
        OllamaChatProvider::new(config, Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>)
            .unwrap()
            .with_image_resolver(Arc::new(resolver));
    let plan = make_plan(
        100,
        request_model,
        vec![user_message(
            100,
            vec![ContentBlock::ImageRef {
                blob_ref: blob_ref.clone(),
                media_type: "image/png".to_owned(),
            }],
        )],
    );
    let (tx, _rx) = mpsc::channel(8);
    provider.stream_turn_typed(plan, tx).await.unwrap();
    let stream_requests = broker.stream_requests();
    let wire = serde_json::from_slice(&stream_requests[0].body).unwrap();
    (broker, wire, blob_ref)
}

#[tokio::test]
async fn brokered_show_probe_controls_images_and_failures_degrade_to_placeholders() {
    let (vision_broker, vision_wire, _) = run_capability_probe_case(
        "private-vision",
        None,
        "private-vision",
        Ok(capability_response(
            br#"{"capabilities":["completion","vision"]}"#.to_vec(),
        )),
    )
    .await;
    assert!(vision_wire["messages"][0]["images"].is_array());
    let vision_probes = vision_broker.probe_requests();
    let probe = &vision_probes[0];
    assert_eq!(probe.url, "http://127.0.0.1:11434/api/show");
    assert_eq!(probe.redirect_policy, RedirectPolicy::DenyAll);
    assert_eq!(
        serde_json::from_slice::<Value>(&probe.body).unwrap(),
        json!({"model": "private-vision", "verbose": false})
    );
    assert_eq!(probe.timeout_ms, 10_000);

    let mut redirected =
        capability_response(br#"{"capabilities":["completion","vision"]}"#.to_vec());
    redirected.redirect_count = 1;

    for probe in [
        Ok(capability_response(
            br#"{"capabilities":["completion"]}"#.to_vec(),
        )),
        Ok(capability_response(
            br#"{"capabilities":"vision"}"#.to_vec(),
        )),
        Ok(capability_response(vec![
            b' ';
            MAX_OLLAMA_SHOW_RESPONSE_BYTES + 1
        ])),
        Ok(redirected),
        Err(SdkError::Internal("show unavailable".to_owned())),
    ] {
        let (_, wire, blob_ref) =
            run_capability_probe_case("private-text", None, "private-text", probe).await;
        assert_eq!(
            wire["messages"][0]["content"],
            format!("[image_ref: image/png {blob_ref}]")
        );
        assert!(wire["messages"][0].get("images").is_none());
    }
}

#[tokio::test]
async fn transient_show_failures_are_retried_on_a_later_turn() {
    let transient_responses = [
        Err(SdkError::Internal("show transport unavailable".to_owned())),
        Err(SdkError::TimedOut("show timed out".to_owned())),
        Ok(capability_status_response(
            408,
            br#"{"error":"request timeout"}"#.to_vec(),
        )),
        Ok(capability_status_response(
            429,
            br#"{"error":"rate limited"}"#.to_vec(),
        )),
        Ok(capability_status_response(
            503,
            br#"{"error":"restarting"}"#.to_vec(),
        )),
    ];

    for (case, transient) in transient_responses.into_iter().enumerate() {
        let bytes = format!("\u{89}PNG-transient-{case}").into_bytes();
        let blob_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&bytes));
        let mut resolver = InMemoryImagePayloadResolver::new();
        resolver.insert(blob_ref.clone(), bytes);

        let broker = Arc::new(ScriptedRetryBroker::default());
        broker.push_probe(transient);
        broker.push_probe(Ok(capability_response(
            br#"{"capabilities":["completion","vision"]}"#.to_vec(),
        )));
        for _ in 0..2 {
            broker.push_http(
                200,
                &[],
                vec![Ok(
                    b"{\"message\":{\"role\":\"assistant\",\"content\":\"ok\"},\"done\":true,\"done_reason\":\"stop\"}\n"
                        .to_vec(),
                )],
            );
        }
        let provider = OllamaChatProvider::new(
            OllamaChatConfig::new(
                None,
                "transient-vision",
                ProviderAccountAffinity::new("acct-transient-probe").unwrap(),
            ),
            Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>,
        )
        .unwrap()
        .with_image_resolver(Arc::new(resolver));

        let first = run_capability_image_turn(
            &provider,
            &broker,
            110 + case as u64 * 2,
            "transient-vision",
            &blob_ref,
        )
        .await;
        let second = run_capability_image_turn(
            &provider,
            &broker,
            111 + case as u64 * 2,
            "transient-vision",
            &blob_ref,
        )
        .await;

        assert!(first["messages"][0].get("images").is_none());
        assert!(second["messages"][0]["images"].is_array());
        assert_eq!(broker.probe_requests().len(), 2);
    }
}

#[tokio::test]
async fn oversized_show_response_is_refused_at_the_incremental_limit() {
    let bytes = b"\x89PNG\r\n\x1a\noversized-probe".to_vec();
    let blob_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&bytes));
    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(blob_ref.clone(), bytes);

    let broker = Arc::new(ScriptedRetryBroker::default());
    broker.push_probe_stream(
        200,
        vec![
            Ok(vec![b' '; MAX_OLLAMA_SHOW_RESPONSE_BYTES]),
            Ok(vec![b' '; 1]),
        ],
    );
    for _ in 0..2 {
        broker.push_http(
            200,
            &[],
            vec![Ok(
                b"{\"message\":{\"role\":\"assistant\",\"content\":\"ok\"},\"done\":true,\"done_reason\":\"stop\"}\n"
                    .to_vec(),
            )],
        );
    }
    let provider = OllamaChatProvider::new(
        OllamaChatConfig::new(
            None,
            "oversized-show",
            ProviderAccountAffinity::new("acct-oversized-show").unwrap(),
        ),
        Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>,
    )
    .unwrap()
    .with_image_resolver(Arc::new(resolver));

    for turn_id in [130, 131] {
        let wire =
            run_capability_image_turn(&provider, &broker, turn_id, "oversized-show", &blob_ref)
                .await;
        assert!(wire["messages"][0].get("images").is_none());
    }
    assert_eq!(broker.probe_requests().len(), 1);
}

#[tokio::test]
async fn malformed_and_definitive_non_vision_show_answers_are_cached() {
    let responses = [
        capability_response(br#"{"capabilities":"vision"}"#.to_vec()),
        capability_response(br#"{"capabilities":["completion"]}"#.to_vec()),
        capability_status_response(404, br#"{"error":"model not found"}"#.to_vec()),
    ];

    for (case, response) in responses.into_iter().enumerate() {
        let bytes = format!("\u{89}PNG-definitive-{case}").into_bytes();
        let blob_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&bytes));
        let mut resolver = InMemoryImagePayloadResolver::new();
        resolver.insert(blob_ref.clone(), bytes);

        let broker = Arc::new(ScriptedRetryBroker::default());
        broker.push_probe(Ok(response));
        broker.push_probe(Ok(capability_response(
            br#"{"capabilities":["vision"]}"#.to_vec(),
        )));
        for _ in 0..2 {
            broker.push_http(
                200,
                &[],
                vec![Ok(
                    b"{\"message\":{\"role\":\"assistant\",\"content\":\"ok\"},\"done\":true,\"done_reason\":\"stop\"}\n"
                        .to_vec(),
                )],
            );
        }
        let provider = OllamaChatProvider::new(
            OllamaChatConfig::new(
                None,
                "definitive-text",
                ProviderAccountAffinity::new("acct-definitive-probe").unwrap(),
            ),
            Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>,
        )
        .unwrap()
        .with_image_resolver(Arc::new(resolver));

        for turn_id in [140 + case as u64 * 2, 141 + case as u64 * 2] {
            let wire = run_capability_image_turn(
                &provider,
                &broker,
                turn_id,
                "definitive-text",
                &blob_ref,
            )
            .await;
            assert!(wire["messages"][0].get("images").is_none());
        }
        assert_eq!(broker.probe_requests().len(), 1);
    }
}

#[tokio::test]
async fn normalized_model_ids_reuse_one_show_capability() {
    let bytes = b"\x89PNG\r\n\x1a\nnormalized-cache".to_vec();
    let blob_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&bytes));
    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(blob_ref.clone(), bytes);

    let broker = Arc::new(ScriptedRetryBroker::default());
    broker.push_probe(Ok(capability_response(
        br#"{"capabilities":["vision"]}"#.to_vec(),
    )));
    for _ in 0..2 {
        broker.push_http(
            200,
            &[],
            vec![Ok(
                b"{\"message\":{\"role\":\"assistant\",\"content\":\"ok\"},\"done\":true,\"done_reason\":\"stop\"}\n"
                    .to_vec(),
            )],
        );
    }
    let provider = OllamaChatProvider::new(
        OllamaChatConfig::new(
            None,
            "configured-model",
            ProviderAccountAffinity::new("acct-normalized-cache").unwrap(),
        ),
        Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>,
    )
    .unwrap()
    .with_image_resolver(Arc::new(resolver));

    for (turn_id, model) in [(150, " Vision-Model "), (151, "vision-model")] {
        let wire = run_capability_image_turn(&provider, &broker, turn_id, model, &blob_ref).await;
        assert!(wire["messages"][0]["images"].is_array());
    }
    assert_eq!(broker.probe_requests().len(), 1);
}

fn spawn_capability_image_turn(
    provider: Arc<OllamaChatProvider>,
    turn_id: u64,
    model: &str,
    blob_ref: BlobRef,
) -> tokio::task::JoinHandle<()> {
    let model = model.to_owned();
    tokio::spawn(async move {
        let (tx, _rx) = mpsc::channel(8);
        provider
            .stream_turn_typed(capability_image_plan(turn_id, &model, &blob_ref), tx)
            .await
            .unwrap();
    })
}

fn blocking_probe_provider() -> (Arc<OllamaChatProvider>, Arc<BlockingProbeBroker>, BlobRef) {
    let bytes = b"\x89PNG\r\n\x1a\nsingle-flight".to_vec();
    let blob_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&bytes));
    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(blob_ref.clone(), bytes);
    let broker = Arc::new(BlockingProbeBroker::new());
    let provider = OllamaChatProvider::new(
        OllamaChatConfig::new(
            None,
            "configured-model",
            ProviderAccountAffinity::new("acct-probe-concurrency").unwrap(),
        ),
        Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>,
    )
    .unwrap()
    .with_image_resolver(Arc::new(resolver));
    (Arc::new(provider), broker, blob_ref)
}

#[tokio::test]
async fn different_model_probes_do_not_globally_serialize() {
    let (provider, broker, blob_ref) = blocking_probe_provider();
    let first =
        spawn_capability_image_turn(Arc::clone(&provider), 160, "vision-a", blob_ref.clone());
    broker.wait_for_probe_count(1).await;

    let second =
        spawn_capability_image_turn(Arc::clone(&provider), 161, "vision-b", blob_ref.clone());
    tokio::time::timeout(Duration::from_secs(1), broker.wait_for_probe_count(2))
        .await
        .expect("a different model probe must start while the first is blocked");
    broker.release_probes(2);

    first.await.unwrap();
    second.await.unwrap();
    assert_eq!(broker.count.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn the_same_normalized_model_probe_is_single_flight() {
    let (provider, broker, blob_ref) = blocking_probe_provider();
    let first = spawn_capability_image_turn(
        Arc::clone(&provider),
        162,
        " Single-Flight ",
        blob_ref.clone(),
    );
    broker.wait_for_probe_count(1).await;

    let second = spawn_capability_image_turn(
        Arc::clone(&provider),
        163,
        "single-flight",
        blob_ref.clone(),
    );
    tokio::task::yield_now().await;
    assert_eq!(broker.count.load(Ordering::SeqCst), 1);
    broker.release_probes(1);

    first.await.unwrap();
    second.await.unwrap();
    assert_eq!(broker.count.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn per_turn_override_is_probed_and_authenticated_show_request_is_scoped() {
    let secret_handle = SecretHandleId::new("ollama-api-key").unwrap();
    let bytes = b"\x89PNG\r\n\x1a\noverride".to_vec();
    let blob_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&bytes));
    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(blob_ref.clone(), bytes);
    let broker = Arc::new(ScriptedRetryBroker::default());
    broker.push_probe(Ok(capability_response(
        br#"{"capabilities":["completion"]}"#.to_vec(),
    )));
    broker.push_http(
        200,
        &[],
        vec![Ok(
            b"{\"message\":{\"role\":\"assistant\",\"content\":\"ok\"},\"done\":true,\"done_reason\":\"stop\"}\n"
                .to_vec(),
        )],
    );
    let config = OllamaChatConfig::new(
        None,
        "known-vision",
        ProviderAccountAffinity::new("acct-override-probe").unwrap(),
    )
    .with_supports_vision(true)
    .with_secret_handle(secret_handle.clone())
    .with_custom_header("Host", "attacker.invalid")
    .with_custom_header("Content-Type", "text/plain")
    .with_custom_header("Accept", "text/plain")
    .with_custom_header("Content-Length", "1")
    .with_custom_header("Authorization", "Bearer caller-secret")
    .with_custom_header("Proxy-Authorization", "Basic caller-secret")
    .with_custom_header("X-Api-Key", "caller-secret")
    .with_custom_header("X-Trace", "trace-value");
    let provider =
        OllamaChatProvider::new(config, Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>)
            .unwrap()
            .with_image_resolver(Arc::new(resolver));
    let plan = make_plan(
        101,
        "per-turn-text-only",
        vec![user_message(
            101,
            vec![ContentBlock::ImageRef {
                blob_ref: blob_ref.clone(),
                media_type: "image/png".to_owned(),
            }],
        )],
    );
    let (tx, _rx) = mpsc::channel(8);
    provider.stream_turn_typed(plan, tx).await.unwrap();

    let probes = broker.probe_requests();
    let probe = &probes[0];
    assert_eq!(probe.secret_handle.as_ref(), Some(&secret_handle));
    assert_eq!(probe.credential_header.as_deref(), Some("authorization"));
    assert_eq!(probe.credential_prefix.as_deref(), Some("Bearer "));
    assert_eq!(probe.redirect_policy, RedirectPolicy::DenyAll);
    assert_eq!(
        serde_json::from_slice::<Value>(&probe.body).unwrap()["model"],
        "per-turn-text-only"
    );
    assert_eq!(
        probe.headers.get("content-type").map(String::as_str),
        Some("application/json")
    );
    assert_eq!(
        probe.headers.get("accept").map(String::as_str),
        Some("application/json")
    );
    assert_eq!(
        probe.headers.get("x-trace").map(String::as_str),
        Some("trace-value")
    );
    for blocked in [
        "host",
        "content-length",
        "authorization",
        "proxy-authorization",
        "x-api-key",
    ] {
        assert!(!probe.headers.contains_key(blocked), "{blocked}");
    }
    let stream_requests = broker.stream_requests();
    let chat = &stream_requests[0];
    assert_eq!(
        chat.headers.get("content-type").map(String::as_str),
        Some("application/json")
    );
    assert_eq!(
        chat.headers.get("accept").map(String::as_str),
        Some("application/x-ndjson, application/json")
    );
    assert_eq!(
        chat.headers.get("x-trace").map(String::as_str),
        Some("trace-value")
    );
    for blocked in [
        "host",
        "content-length",
        "authorization",
        "proxy-authorization",
        "x-api-key",
    ] {
        assert!(!chat.headers.contains_key(blocked), "{blocked}");
    }
    let wire: Value = serde_json::from_slice(&stream_requests[0].body).unwrap();
    assert_eq!(
        wire["messages"][0]["content"],
        format!("[image_ref: image/png {blob_ref}]")
    );
    assert!(wire["messages"][0].get("images").is_none());
}

#[tokio::test]
async fn show_capability_is_cached_per_model() {
    let bytes = b"\x89PNG\r\n\x1a\ncache".to_vec();
    let blob_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&bytes));
    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(blob_ref.clone(), bytes);
    let broker = Arc::new(ScriptedRetryBroker::default());
    broker.push_probe(Ok(capability_response(
        br#"{"capabilities":["completion","vision"]}"#.to_vec(),
    )));
    for _ in 0..2 {
        broker.push_http(
            200,
            &[],
            vec![Ok(
                b"{\"message\":{\"role\":\"assistant\",\"content\":\"ok\"},\"done\":true,\"done_reason\":\"stop\"}\n"
                    .to_vec(),
            )],
        );
    }
    let provider = OllamaChatProvider::new(
        OllamaChatConfig::new(
            None,
            "private-cached",
            ProviderAccountAffinity::new("acct-cache-probe").unwrap(),
        ),
        Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>,
    )
    .unwrap()
    .with_image_resolver(Arc::new(resolver));
    for turn_id in [102, 103] {
        let plan = make_plan(
            turn_id,
            "private-cached",
            vec![user_message(
                turn_id,
                vec![ContentBlock::ImageRef {
                    blob_ref: blob_ref.clone(),
                    media_type: "image/png".to_owned(),
                }],
            )],
        );
        let (tx, _rx) = mpsc::channel(8);
        provider.stream_turn_typed(plan, tx).await.unwrap();
    }
    assert_eq!(broker.probe_requests().len(), 1);
    assert_eq!(broker.stream_requests().len(), 2);
}
