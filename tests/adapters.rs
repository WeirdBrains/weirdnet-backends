//! The adapters against a fake engine (`examples/mock_engine.rs`): launch, readiness, streamed
//! chat with reasoning, tool calls and prefixes, completions, embeddings, swap groups, idle
//! unload, wrapping a stock server, crash restarts and MLX-LM behind its proxy; and raw infer/2
//! through `ModelHost`; native video forwarding and speech out (llama-server and vLLM-Omni
//! `/v1/audio/speech`) through `ModelHost`.

mod common;

use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use weirdnet_agent::remote::catalog::VIDEO_FALLBACK;
use weirdnet_agent::remote::catalog::{ModelState as CatalogState, Purpose};
use weirdnet_agent::remote::infer::Admission;
use weirdnet_agent::remote::infer::v2::{EmbedRequest, Prefix, Request, Sampling, ScriptTurn, SpeakRequest, TranscribeRequest, Voice};
use weirdnet_agent::remote::pool::{NoEvents, Pool};
use weirdnet_agent::remote::{Authorize, Caller, RemoteError};
use weirdnet_agent::speech::{AudioFormat, SpeechProfile};
use weirdnet_agent::{CancelToken, ContentPart, MediaLimits, Message, Modalities, ToolSpec};
use weirdnet_backends::{
    AdapterChange, Capabilities, Chunk, EngineKind, LoraAdapter, ModelHost, ModelLaunch, ModelState, RAW_INFER_PROTOCOL, RawInferDialer, Supervisor,
    SupervisorEvent, Wrap,
};

use common::{launch, serve, supervisor};

async fn collect(sup: &Supervisor, id: &str, req: &Request) -> Vec<Chunk> {
    let mut s = sup.chat(id, req).await.unwrap();
    let mut out = Vec::new();
    while let Some(c) = s.next().await {
        out.push(c.unwrap());
    }
    out
}

fn text(chunks: &[Chunk]) -> String {
    chunks.iter().filter_map(|c| if let Chunk::Text(t) = c { Some(t.as_str()) } else { None }).collect()
}

fn chat_reasoning_tools_prefix_completion_and_embeddings() {
    common::block_on(async {
        let mut embed = launch("embed", EngineKind::Llamacpp);
        embed.embedding = true;
        let sup = supervisor(vec![launch("chat", EngineKind::Llamacpp), launch("big", EngineKind::Vllm), embed]);
        assert_eq!(sup.state("chat"), Some(ModelState::Unloaded));
        let err = sup.chat("chat", &Request::messages(vec![Message::user("hi")])).await.err().unwrap();
        assert!(matches!(err, RemoteError::Unavailable { .. }), "{err:?}");

        sup.load("chat").await.unwrap();
        assert_eq!(sup.state("chat"), Some(ModelState::Ready));

        let chunks = collect(&sup, "chat", &Request::messages(vec![Message::user("think about it")])).await;
        assert_eq!(chunks.first(), Some(&Chunk::Reasoning("hmm".into())));
        assert_eq!(text(&chunks), "Hello from chat! You said: think about it");
        match chunks.last().unwrap() {
            Chunk::Done { finish_reason, usage } => {
                assert_eq!(finish_reason.as_deref(), Some("stop"));
                assert_eq!(usage.unwrap().prompt_tokens, 5);
            }
            other => panic!("{other:?}"),
        }

        let req = Request::messages(vec![Message::user("x")]).with_tools(vec![ToolSpec::new("lookup", "look it up")]);
        let mut calls = weirdnet_backends::ToolCalls::default();
        for c in collect(&sup, "chat", &req).await {
            if let Chunk::ToolCall { index, id, name, arguments } = c {
                calls.push(index, id, name, &arguments);
            }
        }
        let calls = calls.finish();
        assert_eq!((calls[0].id.as_str(), calls[0].name.as_str()), ("call_1", "lookup"));
        assert_eq!(calls[0].arguments, serde_json::json!({"q": "x"}));

        let req = Request::messages(vec![Message::user("hi")]).with_prefix(Prefix::new("Hello ", ""));
        assert_eq!(text(&collect(&sup, "chat", &req).await), "world");

        let mut s = sup.complete("chat", "Tell me", &Sampling::default(), None).await.unwrap();
        let mut done = String::new();
        while let Some(c) = s.next().await {
            if let Chunk::Text(t) = c.unwrap() {
                done.push_str(&t);
            }
        }
        assert_eq!(done, " once upon a time");

        // vLLM's flags and key variable.
        sup.load("big").await.unwrap();
        assert_eq!(text(&collect(&sup, "big", &Request::messages(vec![Message::user("yo")])).await), "Hello from big! You said: yo");

        sup.load("embed").await.unwrap();
        let (vectors, tokens) = sup.embed("embed", &["one two".into(), "three".into()]).await.unwrap();
        assert_eq!((vectors, tokens), (vec![vec![7.0, 2.0, 1.0, 0.0], vec![5.0, 1.0, 1.0, 0.0]], 2));
        sup.shutdown().await;
        assert_eq!(sup.state("chat"), Some(ModelState::Unloaded));
    })
}

fn swap_groups_and_idle_unload() {
    common::block_on(async {
        let mut a = launch("a", EngineKind::Llamacpp);
        a.swap_group = Some("gpu".into());
        let mut b = launch("b", EngineKind::Llamacpp);
        b.swap_group = Some("gpu".into());
        let mut idle = launch("idle", EngineKind::Llamacpp);
        idle.idle_ttl = Some(Duration::from_millis(1500));
        let sup = supervisor(vec![a, b, idle]);
        let mut events = sup.subscribe();
        sup.load("a").await.unwrap();
        sup.load("b").await.unwrap();
        assert_eq!((sup.state("a"), sup.state("b")), (Some(ModelState::Unloaded), Some(ModelState::Ready)), "one model per swap group");

        let row = |id: &str| sup.status().into_iter().find(|r| r.id == id).unwrap();
        assert_eq!((row("idle").keep_warm_secs, row("idle").unload_in_secs), (Some(1), None), "not loaded: no countdown");
        assert_eq!(row("a").keep_warm_secs, None, "kept loaded");
        sup.load("idle").await.unwrap();
        assert_eq!(row("idle").unload_in_secs, Some(2), "ready and idle: the time left, rounded up");
        assert!(sup.reap_idle().await.is_empty(), "inside its window");
        tokio::time::sleep(Duration::from_millis(1700)).await;
        assert_eq!(row("idle").unload_in_secs, Some(0));
        assert_eq!(sup.reap_idle().await, vec!["idle".to_string()]);
        assert_eq!(row("idle").unload_in_secs, None);
        assert_eq!(sup.state("idle"), Some(ModelState::Unloaded));
        let mut seen = Vec::new();
        while let Ok(e) = events.try_recv() {
            seen.push(e);
        }
        assert!(seen.contains(&SupervisorEvent::Unloaded { model: "idle".into(), idle: true }), "{seen:?}");
        sup.shutdown().await;
    })
}

fn wraps_a_loopback_server_and_refuses_others() {
    common::block_on(async {
        // Run the mock as a "stock server" the node does not own.
        let port = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        let mut child = tokio::process::Command::new(common::mock_engine())
            .args(["--host", "127.0.0.1", "--port", &port.to_string(), "--alias", "stock"])
            .env("WEIRDNET_MOCK_LOAD_MS", "0")
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let mut stock = launch("stock", EngineKind::Llamacpp);
        stock.wrap = Some(Wrap { url: format!("http://127.0.0.1:{port}"), api_key: None });
        let mut remote = launch("remote", EngineKind::Llamacpp);
        remote.wrap = Some(Wrap { url: "http://192.0.2.1:8080".into(), api_key: None });
        let sup = supervisor(vec![stock, remote]);
        let mut ok = false;
        for _ in 0..50 {
            if sup.load("stock").await.is_ok() {
                ok = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert!(ok, "wrapped server never came up");
        assert!(sup.status().iter().any(|m| m.id == "stock" && m.wrapped && m.pid.is_none()));
        assert_eq!(text(&collect(&sup, "stock", &Request::messages(vec![Message::user("hi")])).await), "Hello from stock! You said: hi");
        assert!(sup.load("remote").await.is_err(), "non-loopback wrap is refused");
        sup.unload("stock").await.unwrap();
        assert!(child.try_wait().unwrap().is_none(), "unload only detaches a wrapped server");
        child.kill().await.unwrap();
    })
}

#[cfg(unix)]
fn crash_restarts_then_crash_loop() {
    common::block_on(async {
        let sup = supervisor(vec![launch("crashy", EngineKind::Llamacpp)]);
        let mut events = sup.subscribe();
        let kill = |sup: &Supervisor| {
            let pid = sup.status()[0].pid.unwrap();
            unsafe { libc::kill(pid as i32, libc::SIGKILL) };
        };
        sup.load("crashy").await.unwrap();
        kill(&sup);
        // Restarted after the backoff.
        let mut restarted = false;
        for _ in 0..50 {
            tokio::time::sleep(Duration::from_millis(100)).await;
            if sup.state("crashy") == Some(ModelState::Ready) && sup.status()[0].crashes == 1 {
                restarted = true;
                break;
            }
        }
        assert!(restarted, "{:?}", sup.status());
        kill(&sup);
        let mut looped = false;
        for _ in 0..50 {
            tokio::time::sleep(Duration::from_millis(100)).await;
            while let Ok(e) = events.try_recv() {
                looped |= matches!(e, SupervisorEvent::CrashLoop { .. });
            }
            if looped {
                break;
            }
        }
        assert!(looped);
        assert!(sup.load("crashy").await.is_err(), "a crash loop refuses plain loads");
        sup.load_with("crashy", true).await.unwrap();
        sup.shutdown().await;
    })
}

/// The port an engine was told is taken before it binds: by a server that answers in its place
/// (another key), or so the engine can't bind and exits (its log says so, or another process
/// holds the port). Each time the launch goes again on a new port, and it is not a crash.
fn a_taken_port_is_retried_on_another() {
    common::block_on(async {
        for (mode, engine) in
            [("impostor", EngineKind::Llamacpp), ("impostor", EngineKind::Vllm), ("in-use", EngineKind::Llamacpp), ("held", EngineKind::Vllm)]
        {
            let dir = tempfile::tempdir().unwrap();
            let marker = dir.path().join("raced");
            let mut cfg = match engine {
                EngineKind::Vllm => weirdnet_backends::EngineConfig::vllm(common::mock_engine()),
                _ => weirdnet_backends::EngineConfig::llamacpp(common::mock_engine()),
            };
            cfg.extra_args = vec!["--mock-port-race".into(), mode.into(), marker.display().to_string()];
            let opts = weirdnet_backends::SupervisorOptions { log_dir: Some(dir.path().join("logs")), ..common::opts() };
            let sup = Supervisor::new(vec![cfg], vec![launch("m", engine)], opts);
            let mut events = sup.subscribe();
            sup.load("m").await.unwrap_or_else(|e| panic!("{mode}: {e}"));
            assert!(marker.exists(), "{mode}: the first launch raced");
            let st = &sup.status()[0];
            assert_eq!((st.state.clone(), st.crashes), (ModelState::Ready, 0), "{mode}");
            while let Ok(e) = events.try_recv() {
                assert!(!matches!(e, SupervisorEvent::Crashed { .. } | SupervisorEvent::CrashLoop { .. }), "{mode}: {e:?}");
            }
            let chunks = collect(&sup, "m", &Request::messages(vec![Message::user("hi")])).await;
            assert_eq!(text(&chunks), "Hello from m! You said: hi", "{mode}: answered by this launch's engine");
            sup.shutdown().await;
        }
    })
}

fn raw_infer2_through_the_model_host() {
    common::block_on(async {
        let mut embed = launch("embed", EngineKind::Llamacpp);
        embed.embedding = true;
        let sup = supervisor(vec![launch("chat", EngineKind::Llamacpp), launch("cold", EngineKind::Llamacpp), embed]);
        sup.load("chat").await.unwrap();
        sup.load("embed").await.unwrap();
        let auth: Arc<dyn Authorize> =
            Arc::new(|c: &Caller| if c.peer == "inference-node" { Ok(()) } else { Err(RemoteError::refused("unknown-device")) });
        let host = Arc::new(ModelHost::new(sup.clone(), auth).with_default("chat"));
        let dialer = serve("model-node", host.clone(), Admission::new(2));
        let pool = Pool::new(Arc::new(dialer), vec!["model-node".to_string()]);
        let cancel = CancelToken::new();

        let answer = pool.infer(Request::messages(vec![Message::user("think hi")]).raw(), &NoEvents, &cancel).await.unwrap();
        assert_eq!((answer.text.as_str(), answer.reasoning.as_str()), ("Hello from chat! You said: think hi", "hmm"));
        assert_eq!(answer.finish_reason.as_deref(), Some("stop"));
        assert_eq!(answer.usage.unwrap().completion_tokens, 8);
        assert!(host.speed("chat").ttft_ms.is_some());

        let tools = Request::messages(vec![Message::user("q")]).with_tools(vec![ToolSpec::new("lookup", "")]).raw();
        let answer = pool.infer(tools, &NoEvents, &cancel).await.unwrap();
        assert_eq!((answer.tool_calls.len(), answer.finish_reason.as_deref()), (1, Some("tool_calls")));

        // Not loaded: refused, unless the request waits for the model.
        let cold = Request::messages(vec![Message::user("hi")]).with_model("cold").raw();
        let err = pool.infer(cold.clone(), &NoEvents, &cancel).await.unwrap_err();
        assert!(matches!(err.error, RemoteError::Unavailable { .. }), "{:?}", err.error);
        let mut waiting = cold;
        waiting.wait_for_model = true;
        assert_eq!(pool.infer(waiting, &NoEvents, &cancel).await.unwrap().text, "Hello from cold! You said: hi");

        // A raw prompt goes to /v1/completions.
        let answer = pool.infer(Request::prompt("Long ago").raw(), &NoEvents, &cancel).await.unwrap();
        assert_eq!((answer.text.as_str(), answer.finish_reason.as_deref()), (" once upon a time", Some("length")));
        assert_eq!(answer.usage.map(|u| (u.prompt_tokens, u.completion_tokens)), Some((2, 4)));

        let e = pool.embed(EmbedRequest::new(vec!["a b".into(), "c".into()]).with_model("embed"), &cancel).await.unwrap();
        assert_eq!(e.vectors, vec![vec![3.0, 2.0, 1.0, 0.0], vec![1.0, 1.0, 1.0, 0.0]]);
        assert_eq!(e.usage.map(|u| u.prompt_tokens), Some(2), "one token per input from the mock engine");

        // RawInferDialer: this memory node serves only infer/2 (a 0.1.0 model node), so the
        // dialer falls back and remembers it; a node on the new id is used directly.
        let raw = Arc::new(RawInferDialer::new(Arc::new(serve("model-node", host.clone(), Admission::new(2)))));
        let p = Pool::new(raw.clone(), vec!["model-node".to_string()]);
        assert_eq!(
            p.infer(Request::messages(vec![Message::user("hi")]).raw(), &NoEvents, &cancel).await.unwrap().text,
            "Hello from chat! You said: hi"
        );
        assert!(raw.is_legacy("model-node"));
        let new_only = weirdnet_agent::remote::MemoryDialer::new();
        let h = host.clone();
        new_only.route_only("new", &[RAW_INFER_PROTOCOL], move |ch, _| {
            let h = h.clone();
            tokio::spawn(async move {
                let _ = weirdnet_agent::remote::infer::v2::serve(ch, Caller::new("inference-node"), h.as_ref(), &Admission::new(1)).await;
            });
        });
        let raw = Arc::new(RawInferDialer::new(Arc::new(new_only)));
        let p = Pool::new(raw.clone(), vec!["new".to_string()]);
        assert_eq!(
            p.infer(Request::messages(vec![Message::user("yo")]).raw(), &NoEvents, &cancel).await.unwrap().text,
            "Hello from chat! You said: yo"
        );
        assert!(!raw.is_legacy("new"));

        host.set_draining(true);
        let err = pool.infer(Request::messages(vec![Message::user("hi")]).raw(), &NoEvents, &cancel).await.unwrap_err();
        assert!(matches!(err.error, RemoteError::Unavailable { .. }), "{:?}", err.error);
        sup.shutdown().await;
    })
}

fn mlx_behind_its_proxy() {
    common::block_on(async {
        let mut emb = launch("mlx-embed", EngineKind::Mlx);
        emb.embedding = true;
        let sup = supervisor(vec![launch("qwen", EngineKind::Mlx), emb, launch("gguf", EngineKind::Llamacpp)]);
        // The fake MLX-LM answers /health at once but completions only after this long; the
        // supervisor must wait for a real token.
        let started = std::time::Instant::now();
        sup.load("qwen").await.unwrap();
        assert!(started.elapsed() >= Duration::from_millis(200), "ready before the weights were in");
        assert_eq!(sup.state("qwen"), Some(ModelState::Ready));
        // The request names the pool id; the engine only knows `default_model`.
        let chunks = collect(&sup, "qwen", &Request::messages(vec![Message::user("hi")])).await;
        assert_eq!(text(&chunks), "Hello from default_model! You said: hi");
        let mut s = sup.complete("qwen", "Tell me", &Sampling::default(), None).await.unwrap();
        let mut out = String::new();
        while let Some(c) = s.next().await {
            if let Chunk::Text(t) = c.unwrap() {
                out.push_str(&t);
            }
        }
        assert_eq!(out, " once upon a time");

        let err = sup.embed("qwen", &["x".into()]).await.unwrap_err();
        assert!(matches!(err, RemoteError::BadRequest { .. }), "{err:?}");
        let err = sup.load("mlx-embed").await.unwrap_err();
        assert!(matches!(err, RemoteError::BadRequest { .. }), "{err:?}");
        assert!(matches!(sup.state("mlx-embed"), Some(ModelState::Failed(_))));

        let caps = |id: &str| sup.status().into_iter().find(|m| m.id == id).unwrap().capabilities.unwrap();
        assert_eq!(caps("qwen"), Capabilities::text());
        assert!(!caps("qwen").vision && !caps("qwen").audio && !caps("qwen").embeddings);
        assert_eq!(sup.capabilities("gguf"), Some(Capabilities::text()));

        sup.unload("qwen").await.unwrap();
        assert_eq!(sup.state("qwen"), Some(ModelState::Unloaded));
        sup.shutdown().await;

        // A stock mlx_lm.server the node only wraps still goes through the proxy.
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let mut child = tokio::process::Command::new(common::mock_engine())
            .args(["--model", "/m/x", "--host", "127.0.0.1", "--port", &port.to_string(), "--max-tokens", "64"])
            .env("WEIRDNET_MOCK_LOAD_MS", "0")
            .env_remove("LLAMA_API_KEY")
            .env_remove("VLLM_API_KEY")
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let mut stock = launch("stock-mlx", EngineKind::Mlx);
        stock.wrap = Some(Wrap { url: format!("http://127.0.0.1:{port}"), api_key: None });
        let sup = supervisor(vec![stock]);
        let mut ok = false;
        for _ in 0..50 {
            if sup.load("stock-mlx").await.is_ok() {
                ok = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert!(ok, "wrapped MLX server never came up");
        let chunks = collect(&sup, "stock-mlx", &Request::messages(vec![Message::user("yo")])).await;
        assert_eq!(text(&chunks), "Hello from default_model! You said: yo");
        sup.shutdown().await;
        child.kill().await.unwrap();
    })
}

const PNG: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

fn ask(images: usize, audio: bool) -> Vec<Message> {
    let mut parts = vec![ContentPart::text("describe")];
    parts.extend((0..images).map(|_| ContentPart::image(PNG)));
    if audio {
        parts.push(ContentPart::audio("UklGRg==", "wav"));
    }
    vec![Message::user(parts)]
}

/// End to end: pool -> infer/2 -> `ModelHost` -> llama.cpp adapter -> a fake `llama-server`
/// started with `--mmproj`, which counts the images it receives.
fn images_and_audio_reach_llama_server_with_a_projector() {
    common::block_on(async {
        let mut vision = launch("vision", EngineKind::Llamacpp);
        vision.extra_args = vec!["--mmproj".into(), "/models/mmproj-vision.gguf".into()];
        let mut embed = launch("embed", EngineKind::Llamacpp);
        embed.extra_args = vision.extra_args.clone();
        embed.embedding = true;
        let sup = supervisor(vec![vision, launch("text", EngineKind::Llamacpp), embed]);
        sup.load("vision").await.unwrap();
        sup.load("text").await.unwrap();
        let status = sup.status();
        let caps = |id: &str| status.iter().find(|m| m.id == id).unwrap().capabilities.unwrap();
        assert_eq!(caps("vision"), Capabilities::text().with_vision(true).with_audio(true));
        assert_eq!((caps("text"), caps("embed")), (Capabilities::text(), Capabilities::embeddings()));

        let auth: Arc<dyn Authorize> = Arc::new(|_: &Caller| Ok(()));
        let host = Arc::new(ModelHost::new(sup.clone(), auth).with_default("text"));
        let pool = Pool::new(Arc::new(serve("model-node", host, Admission::new(2))), vec!["model-node".to_string()]);
        let cancel = CancelToken::new();
        for images in [1, 3] {
            let a = pool.infer(Request::messages(ask(images, false)).with_model("vision"), &NoEvents, &cancel).await.unwrap();
            assert_eq!(a.text, format!("Hello from vision! You said: describe [{images} image(s)]"));
        }
        let a = pool.infer(Request::messages(ask(1, true)).with_model("vision"), &NoEvents, &cancel).await.unwrap();
        assert_eq!(a.text, "Hello from vision! You said: describe [1 image(s)] [1 audio]");

        // Never on a text-only model, named or the default.
        for req in [Request::messages(ask(1, false)).with_model("text"), Request::messages(ask(1, false))] {
            let e = pool.infer(req, &NoEvents, &cancel).await.unwrap_err();
            assert!(matches!(&e.error, RemoteError::Unsupported { message } if message.contains("`text` does not take images")), "{:?}", e.error);
        }
        let e =
            pool.infer(Request::messages(vec![Message::user(vec![ContentPart::audio("UklGRg==", "wav")])]), &NoEvents, &cancel).await.unwrap_err();
        assert!(matches!(&e.error, RemoteError::Unsupported { message } if message.contains("does not take audio")), "{:?}", e.error);
        let remote = vec![Message::user(vec![ContentPart::image("https://example.com/cat.png")])];
        let e = pool.infer(Request::messages(remote).with_model("vision"), &NoEvents, &cancel).await.unwrap_err();
        assert!(matches!(&e.error, RemoteError::BadRequest { message } if message.contains("data:image")), "{:?}", e.error);
        // Text is unchanged.
        let a = pool.infer(Request::messages(vec![Message::user("hi")]), &NoEvents, &cancel).await.unwrap();
        assert_eq!(a.text, "Hello from text! You said: hi");
        sup.shutdown().await;
    })
}

fn models_added_and_removed_at_run_time() {
    common::block_on(async {
        let sup = supervisor(vec![launch("chat", EngineKind::Llamacpp)]);
        let mut events = sup.subscribe();
        assert!(sup.add_model(launch("chat", EngineKind::Llamacpp)).is_err(), "ids are unique");
        let mut bad = launch("bad", EngineKind::Llamacpp);
        bad.wrap = Some(Wrap { url: "http://example.com:8000".into(), api_key: None });
        assert!(sup.add_model(bad).is_err(), "wrapped servers stay on loopback");
        sup.add_model(launch("new", EngineKind::Llamacpp)).unwrap();
        assert_eq!(sup.state("new"), Some(ModelState::Unloaded));
        assert_eq!(sup.launches().iter().map(|l| l.id.as_str()).collect::<Vec<_>>(), ["chat", "new"]);
        sup.load("new").await.unwrap();
        assert_eq!(text(&collect(&sup, "new", &Request::messages(vec![Message::user("hi")])).await), "Hello from new! You said: hi");
        let gone = sup.remove_model("new").await.unwrap();
        assert_eq!(gone.id, "new");
        assert_eq!(sup.state("new"), None);
        assert!(sup.status().iter().all(|m| m.id != "new"));
        assert!(sup.remove_model("new").await.is_err());
        let mut seen = Vec::new();
        while let Ok(e) = events.try_recv() {
            seen.push(e);
        }
        assert!(seen.contains(&SupervisorEvent::Added { model: "new".into() }), "{seen:?}");
        assert_eq!(seen.last(), Some(&SupervisorEvent::Removed { model: "new".into() }), "{seen:?}");
        sup.shutdown().await;
    })
}

/// A GGUF header: `general.architecture` plus string and u32 keys.
fn gguf(arch: &str, kv: &[(&str, &str)], ints: &[(&str, u32)]) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend(0u64.to_le_bytes());
    out.extend(((1 + kv.len() + ints.len()) as u64).to_le_bytes());
    let s = |out: &mut Vec<u8>, s: &str| {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    };
    for (k, v) in std::iter::once(&("general.architecture", arch)).chain(kv) {
        s(&mut out, k);
        out.extend(8u32.to_le_bytes());
        s(&mut out, v);
    }
    for (k, v) in ints {
        s(&mut out, k);
        out.extend(4u32.to_le_bytes());
        out.extend(v.to_le_bytes());
    }
    out
}

async fn reply(sup: &Supervisor, id: &str) -> Result<String, RemoteError> {
    let mut s = sup.chat(id, &Request::messages(vec![Message::user("hi")])).await?;
    let mut out = String::new();
    while let Some(c) = s.next().await {
        if let Chunk::Text(t) = c? {
            out.push_str(&t);
        }
    }
    Ok(out)
}

fn lora_adapters_on_a_base() {
    common::block_on(async {
        let tmp = tempfile::tempdir().unwrap();
        let w = |name: &str, b: Vec<u8>| {
            let p = tmp.path().join(name);
            std::fs::write(&p, b).unwrap();
            p.display().to_string()
        };
        let lora = || gguf("qwen3", &[("general.type", "adapter"), ("adapter.type", "lora")], &[]);
        let base = w("base.gguf", gguf("qwen3", &[], &[("qwen3.block_count", 1)]));
        let (a, b) = (w("a.gguf", lora()), w("b.gguf", lora()));
        let sup = supervisor(vec![]);
        let mut events = sup.subscribe();
        sup.add_model(ModelLaunch::new("qwen", EngineKind::Llamacpp, &base).with_adapters(vec![LoraAdapter::new("tune-a", &a).with_scale(0.5)]))
            .unwrap();
        assert!(matches!(events.recv().await.unwrap(), SupervisorEvent::Added { model } if model == "qwen"));
        assert!(matches!(events.recv().await.unwrap(), SupervisorEvent::Added { model } if model == "tune-a"));
        let rows = sup.status();
        assert_eq!(rows.iter().map(|r| (r.id.as_str(), r.base.as_deref())).collect::<Vec<_>>(), [("qwen", None), ("tune-a", Some("qwen"))]);
        assert_eq!(rows[1].capabilities, rows[0].capabilities);
        assert!(sup.add_model(ModelLaunch::new("tune-a", EngineKind::Llamacpp, &base)).is_err(), "adapter ids are taken too");

        sup.load("tune-a").await.unwrap();
        assert_eq!((sup.state("qwen"), sup.state("tune-a")), (Some(ModelState::Ready), Some(ModelState::Ready)), "loading an adapter loads its base");
        assert!(reply(&sup, "tune-a").await.unwrap().starts_with("Hello from qwen+ax0.5!"));
        assert!(reply(&sup, "qwen").await.unwrap().starts_with("Hello from qwen!"), "the base runs without the adapter");

        assert_eq!(sup.add_adapter("qwen", LoraAdapter::new("tune-b", &b)).unwrap(), AdapterChange::NextLoad);
        assert_eq!(sup.state("tune-b"), Some(ModelState::Unloaded));
        assert!(matches!(reply(&sup, "tune-b").await, Err(RemoteError::Unavailable { .. })));
        sup.load("tune-b").await.unwrap();
        assert!(reply(&sup, "tune-b").await.unwrap().starts_with("Hello from qwen+bx1.0!"), "the base restarted with it");
        assert!(reply(&sup, "tune-a").await.unwrap().starts_with("Hello from qwen+ax0.5!"));
        assert!(sup.add_adapter("qwen", LoraAdapter::new("tune-b", &b)).is_err(), "taken");
        assert!(sup.add_adapter("qwen", LoraAdapter::new("bad", &base)).is_err(), "not a LoRA");

        assert!(matches!(sup.unload("tune-a").await, Err(RemoteError::BadRequest { .. })));
        assert!(matches!(sup.remove_model("tune-a").await, Err(RemoteError::BadRequest { .. })));
        assert!(sup.embed("tune-a", &["x".into()]).await.is_err());
        sup.remove_adapter("qwen", "tune-b").unwrap();
        assert!(sup.state("tune-b").is_none());
        assert!(reply(&sup, "tune-b").await.is_err());

        let peft = tmp.path().join("vtune");
        std::fs::create_dir(&peft).unwrap();
        std::fs::write(peft.join("adapter_config.json"), br#"{"peft_type":"LORA"}"#).unwrap();
        sup.add_model(
            ModelLaunch::new("big", EngineKind::Vllm, "Qwen/Qwen3-8B").with_adapters(vec![LoraAdapter::new("vtune", peft.display().to_string())]),
        )
        .unwrap();
        sup.load("vtune").await.unwrap();
        assert!(reply(&sup, "vtune").await.unwrap().starts_with("Hello from vtune!"));
        assert!(reply(&sup, "big").await.unwrap().starts_with("Hello from big!"));

        sup.remove_model("qwen").await.unwrap();
        assert!(sup.state("tune-a").is_none(), "removing a base removes its adapters");
        // `big` started with an adapter, so LoRA is on and more go in at run time.
        assert_eq!(sup.add_adapter_live("big", LoraAdapter::new("vlive", "owner/live")).await.unwrap(), AdapterChange::Live);
        assert!(reply(&sup, "vlive").await.unwrap().starts_with("Hello from vlive!"));
        assert_eq!(sup.add_adapter("big", LoraAdapter::new("hub", "owner/lora")).unwrap(), AdapterChange::NextLoad);
        sup.unload("big").await.unwrap();
        assert_eq!(sup.add_adapter("big", LoraAdapter::new("hub2", "owner/lora2")).unwrap(), AdapterChange::Live, "the base isn't running");
        sup.shutdown().await;
    });
}

/// Adding, removing and rescaling adapters while the base keeps running: llama.cpp per-request
/// scales and re-adding a file it has loaded; vLLM run-time loading.
fn live_adapter_changes() {
    common::block_on(async {
        let tmp = tempfile::tempdir().unwrap();
        let w = |name: &str, b: Vec<u8>| {
            let p = tmp.path().join(name);
            std::fs::write(&p, b).unwrap();
            p.display().to_string()
        };
        let lora = || gguf("qwen3", &[("general.type", "adapter"), ("adapter.type", "lora")], &[]);
        let base = w("base.gguf", gguf("qwen3", &[], &[("qwen3.block_count", 1)]));
        let (a, b) = (w("a.gguf", lora()), w("b.gguf", lora()));
        let sup = supervisor(vec![]);
        sup.add_model(ModelLaunch::new("qwen", EngineKind::Llamacpp, &base).with_adapters(vec![LoraAdapter::new("tune-a", &a)])).unwrap();
        sup.load("qwen").await.unwrap();
        let pid = sup.status()[0].pid;
        let scaled = |s: Option<f32>| {
            let mut r = Request::messages(vec![Message::user("hi")]);
            if let Some(s) = s {
                r = r.with_adapter_scale(s);
            }
            r
        };
        assert!(text(&collect(&sup, "tune-a", &scaled(None)).await).starts_with("Hello from qwen+ax1.0!"));
        assert!(text(&collect(&sup, "tune-a", &scaled(Some(0.25))).await).starts_with("Hello from qwen+ax0.25!"), "per request");
        assert!(matches!(sup.chat("qwen", &scaled(Some(0.5))).await.err(), Some(RemoteError::BadRequest { .. })), "not an adapter");
        assert!(matches!(sup.chat("tune-a", &scaled(Some(f32::NAN))).await.err(), Some(RemoteError::BadRequest { .. })));
        let mut s = sup.complete_scaled("tune-a", "Tell me", &Sampling::default(), None, Some(0.5)).await.unwrap();
        while s.next().await.is_some() {}

        sup.set_adapter_scale("tune-a", Some(0.75)).unwrap();
        assert!(reply(&sup, "tune-a").await.unwrap().starts_with("Hello from qwen+ax0.75!"), "the new scale, same engine");
        assert!(sup.set_adapter_scale("qwen", Some(1.0)).is_err());
        assert!(sup.set_adapter_scale("tune-a", Some(100.0)).is_err());

        // Removed then added back (under another id too): the engine still has the file.
        sup.remove_adapter_live("qwen", "tune-a").await.unwrap();
        assert!(reply(&sup, "tune-a").await.is_err());
        assert_eq!(sup.add_adapter_live("qwen", LoraAdapter::new("tune-a2", &a).with_scale(0.5)).await.unwrap(), AdapterChange::Live);
        assert_eq!(sup.state("tune-a2"), Some(ModelState::Ready));
        assert!(reply(&sup, "tune-a2").await.unwrap().starts_with("Hello from qwen+ax0.5!"));
        // A new file can't go into a running llama-server.
        assert_eq!(sup.add_adapter_live("qwen", LoraAdapter::new("tune-b", &b)).await.unwrap(), AdapterChange::NextLoad);
        assert_eq!(sup.status()[0].pid, pid, "the base never restarted");

        // vLLM with run-time LoRA but no adapters at start.
        sup.add_model(ModelLaunch::new("big", EngineKind::Vllm, "Qwen/Qwen3-8B").with_lora_slots(2)).unwrap();
        sup.load("big").await.unwrap();
        let pid = sup.status().iter().find(|r| r.id == "big").unwrap().pid;
        assert_eq!(sup.add_adapter_live("big", LoraAdapter::new("v1", "owner/v1")).await.unwrap(), AdapterChange::Live);
        assert_eq!(sup.state("v1"), Some(ModelState::Ready));
        assert!(reply(&sup, "v1").await.unwrap().starts_with("Hello from v1!"));
        assert!(matches!(sup.chat("v1", &scaled(Some(0.5))).await.err(), Some(RemoteError::BadRequest { .. })), "vLLM takes no scale");
        assert!(sup.set_adapter_scale("v1", Some(0.5)).is_err());
        assert!(sup.add_adapter_live("big", LoraAdapter::new("v2", "owner/broken")).await.is_err(), "the engine refused it");
        assert!(sup.state("v2").is_none(), "and it was taken off again");
        sup.remove_adapter_live("big", "v1").await.unwrap();
        assert!(sup.state("v1").is_none());
        assert_eq!(
            sup.add_adapter_live("big", LoraAdapter::new("v1", "owner/v1")).await.unwrap(),
            AdapterChange::Live,
            "unloaded, so it loads again"
        );
        assert_eq!(sup.status().iter().find(|r| r.id == "big").unwrap().pid, pid, "the base never restarted");

        // Without run-time LoRA a vLLM base must restart.
        sup.add_model(ModelLaunch::new("plain", EngineKind::Vllm, "Qwen/Qwen3-4B")).unwrap();
        sup.load("plain").await.unwrap();
        assert_eq!(sup.add_adapter_live("plain", LoraAdapter::new("p1", "owner/p1")).await.unwrap(), AdapterChange::NextLoad);
        sup.shutdown().await;
    });
}

fn a_reservation_stops_every_engine_and_starts_none() {
    common::block_on(async {
        let sup = supervisor(vec![launch("a", EngineKind::Llamacpp), launch("b", EngineKind::Llamacpp)]);
        let changes = sup.reservation_changes();
        sup.load("a").await.unwrap();
        sup.load("b").await.unwrap();
        assert!(sup.reserve(" ").await.is_err(), "a holder is required");

        let r = sup.reserve("train-1").await.unwrap();
        assert_eq!(r.holder, "train-1");
        assert!(changes.has_changed().unwrap());
        assert_eq!((sup.state("a"), sup.state("b")), (Some(ModelState::Unloaded), Some(ModelState::Unloaded)), "engines stopped");
        assert_eq!(sup.reservation(), Some(r.clone()));
        let err = sup.load_with("a", true).await.unwrap_err();
        assert!(matches!(&err, RemoteError::Unavailable { message } if message.contains("reserved by train-1")), "{err:?}");
        assert_eq!(sup.reserve("train-1").await.unwrap(), r, "the same holder again is a no-op");
        assert!(matches!(sup.reserve("other").await, Err(RemoteError::Unavailable { .. })), "another holder waits");
        assert!(matches!(sup.release("other"), Err(RemoteError::BadRequest { .. })), "only its holder releases it");

        // The host refuses requests, wait_for_model too.
        let host = weirdnet_backends::ModelHost::new(sup.clone(), Arc::new(|_: &Caller| Ok(())));
        let req = Request::messages(vec![Message::user("hi")]).with_model("a").raw().with_wait_for_model(true);
        let refused = weirdnet_agent::remote::infer::InferHost::open_request(&host, &Caller::new("x"), &req);
        assert!(matches!(refused, Err(RemoteError::Unavailable { .. })));

        assert!(sup.release("train-1").unwrap());
        assert!(!sup.release("train-1").unwrap(), "already released");
        assert_eq!(sup.reservation(), None);
        sup.load("a").await.unwrap();
        assert_eq!(sup.state("a"), Some(ModelState::Ready));
        sup.shutdown().await;
    })
}

/// A PCM WAV clip of `millis` of silence at 16 kHz mono 16-bit.
fn wav(millis: u32) -> Vec<u8> {
    let data = 32 * millis;
    let mut out = b"RIFF".to_vec();
    out.extend((36 + data).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend([1, 0, 1, 0]);
    out.extend(16_000u32.to_le_bytes());
    out.extend(32_000u32.to_le_bytes());
    out.extend([2, 0, 16, 0]);
    out.extend(b"data");
    out.extend(data.to_le_bytes());
    out.extend(std::iter::repeat_n(0u8, data as usize));
    out
}

/// A llama.cpp model file and a Qwen2.5-VL-style projector (size-dependent image cost) in `dir`.
fn model_and_projector(dir: &std::path::Path) -> (String, String) {
    let model = dir.join("vl.gguf");
    let llama = [
        ("llama.block_count", 2),
        ("llama.attention.head_count", 4),
        ("llama.attention.head_count_kv", 4),
        ("llama.embedding_length", 256),
        ("llama.context_length", 32768),
    ];
    std::fs::write(&model, gguf("llama", &[], &llama)).unwrap();
    let proj = dir.join("mmproj-vl.gguf");
    let clip = gguf(
        "clip",
        &[("general.type", "mmproj"), ("clip.projector_type", "qwen2.5vl_merger")],
        &[("clip.has_vision_encoder", 1), ("clip.vision.image_size", 560), ("clip.vision.patch_size", 14)],
    );
    std::fs::write(&proj, clip).unwrap();
    (model.to_string_lossy().into_owned(), proj.to_string_lossy().into_owned())
}

/// Limits measured at load: the projector's header, the engine's context per sequence and the
/// operator's settings over both, in the status rows and catalog entries; unknown figures stay
/// absent; a store keeps the record across a restart (without the context).
fn measured_limits_reach_status_and_catalog() {
    common::block_on(async {
        let tmp = tempfile::tempdir().unwrap();
        let (model, proj) = model_and_projector(tmp.path());
        let mut vl = ModelLaunch::new("vl", EngineKind::Llamacpp, model.clone())
            .with_mmproj(proj.clone())
            .with_limits(MediaLimits::new().with_max_images(4).with_image_tokens(1000));
        vl.context = Some(8192);
        vl.slots = Some(2);
        let mut text = launch("text", EngineKind::Llamacpp);
        text.context = Some(2048);
        let bare = launch("bare", EngineKind::Llamacpp);
        let mut big = launch("big", EngineKind::Vllm);
        big.extra_args = vec!["--max-model-len".into(), "16384".into()];
        let sup = supervisor(vec![vl, text, bare, big]);
        sup.set_limits_store(Some(weirdnet_model::ModelStore::new(tmp.path())));
        assert!(sup.measured_limits("vl").is_none(), "nothing measured or kept yet");
        assert_eq!(sup.capabilities("vl").unwrap().limits, MediaLimits::new().with_max_images(4).with_image_tokens(1000), "the operator's alone");
        for id in ["vl", "text", "bare", "big"] {
            sup.load(id).await.unwrap();
        }
        let status = sup.status();
        let row = |id: &str| status.iter().find(|m| m.id == id).unwrap().clone();

        let vl = row("vl");
        assert_eq!((vl.context, vl.context_tokens), (Some(8192), Some(4096)), "8192 over two slots");
        let l = vl.limits();
        assert_eq!((l.max_images, l.image_tokens, l.image_patch), (Some(4), Some(1000), Some(28)), "operator over measured, measured kept");
        assert_eq!((l.image_edge, l.audio_max_seconds, l.audio_tokens_per_minute, l.max_request_bytes), (None, None, None, None), "never invented");
        let entry = vl.catalog_model(CatalogState::Warm);
        assert_eq!((entry.purpose, entry.context, entry.limits), (Purpose::Chat, Some(4096), l));
        let rec = sup.measured_limits("vl").unwrap();
        assert_eq!((rec.limits.context_tokens, rec.trained_context, rec.limits.image_tokens), (Some(4096), Some(32768), Some(4096)));
        assert_eq!(rec.projector.as_deref(), Some("mmproj-vl.gguf"));

        // No files to read: the context alone, and no media figures.
        let text = row("text");
        assert_eq!((text.context_tokens, text.limits()), (Some(2048), MediaLimits::new()));
        assert_eq!(text.catalog_model(CatalogState::Warm).context, Some(2048));
        // The engine says nothing: absent everywhere.
        let bare = row("bare");
        assert_eq!((bare.context_tokens, bare.context), (None, None));
        assert!(sup.measured_limits("bare").is_none());
        assert_eq!(bare.catalog_model(CatalogState::Warm).context, None);
        // vLLM's max_model_len.
        assert_eq!(row("big").context_tokens, Some(16384));
        // Old readers: the new field is left out when unknown.
        assert!(!serde_json::to_string(&bare).unwrap().contains("context_tokens"));
        sup.shutdown().await;

        // A fresh supervisor on the same store: the kept record (without the context) before any load.
        let mut again = ModelLaunch::new("vl", EngineKind::Llamacpp, model.clone()).with_mmproj(proj.clone());
        again.context = Some(8192);
        let sup = supervisor(vec![again]);
        sup.set_limits_store(Some(weirdnet_model::ModelStore::new(tmp.path())));
        let kept = sup.measured_limits("vl").unwrap();
        assert_eq!((kept.limits.context_tokens, kept.limits.image_patch), (None, Some(28)));
        let row = sup.status().into_iter().next().unwrap();
        assert_eq!((row.context_tokens, row.limits().image_tokens), (None, Some(4096)));
        assert_eq!(row.catalog_model(CatalogState::Loadable).context, Some(8192), "the configured context until measured");
        // Another projector: the measurement no longer holds.
        sup.set_projector_live("vl", None).await.unwrap();
        assert!(sup.measured_limits("vl").is_none());
        assert!(sup.capabilities("vl").unwrap().limits.is_unknown());
        sup.shutdown().await;
    })
}

/// Transcription end to end: pool -> infer/2 `Transcribe` -> `ModelHost` -> llama.cpp (an audio
/// projector, chat with `input_audio`) or vLLM (`/v1/audio/transcriptions`).
fn transcription_through_the_model_host() {
    common::block_on(async {
        let voxtral = launch("voxtral", EngineKind::Llamacpp).with_mmproj("/models/mmproj-voxtral.gguf").with_transcribe(true);
        let whisper = launch("whisper", EngineKind::Vllm).with_transcribe(true);
        let deaf = launch("deaf", EngineKind::Llamacpp).with_transcribe(true);
        let mut embed = launch("embed", EngineKind::Llamacpp);
        embed.embedding = true;
        let mlx = launch("mlx", EngineKind::Mlx).with_transcribe(true);
        let sup = supervisor(vec![voxtral, whisper, deaf, embed, launch("chat", EngineKind::Llamacpp), mlx]);

        let purposes: Vec<(String, Purpose, bool)> =
            sup.status().into_iter().map(|r| (r.id.clone(), r.purpose(), r.capabilities.unwrap().transcribe)).collect();
        let want = [
            ("chat", Purpose::Chat, false),
            ("deaf", Purpose::Chat, false),
            ("embed", Purpose::Embedding, false),
            ("mlx", Purpose::Chat, false),
            ("voxtral", Purpose::Transcribe, true),
            ("whisper", Purpose::Transcribe, true),
        ];
        assert_eq!(purposes, want.map(|(i, p, t)| (i.to_string(), p, t)).to_vec(), "no projector, MLX-LM: no transcription");
        assert_eq!(sup.status().iter().find(|r| r.id == "voxtral").unwrap().catalog_model(CatalogState::Loadable).purpose, Purpose::Transcribe);

        let auth: Arc<dyn Authorize> = Arc::new(|_: &Caller| Ok(()));
        let host = Arc::new(ModelHost::new(sup.clone(), auth.clone()).with_default("chat"));
        let pool = Pool::new(Arc::new(serve("model-node", host, Admission::new(2))), vec!["model-node".to_string()]);
        let cancel = CancelToken::new();
        let clip = wav(1500);

        // Nothing loaded: unavailable, named or not.
        let e = pool.transcribe(TranscribeRequest::new(clip.clone(), "wav"), &cancel).await.unwrap_err();
        assert!(e.to_string().contains("transcription model"), "{e:?}");

        sup.load("voxtral").await.unwrap();
        let t = pool.transcribe(TranscribeRequest::new(clip.clone(), "WAV").with_language("fr"), &cancel).await.unwrap();
        assert_eq!(t.model, "voxtral", "the loaded transcriber when none is named");
        assert_eq!(t.transcript.text, format!("heard {} bytes of wav in fr", clip.len()));
        assert_eq!((t.transcript.language.as_deref(), t.transcript.duration_ms), (Some("fr"), Some(1500)));
        assert!(t.transcript.segments.is_empty(), "llama.cpp can't time its text");
        assert_eq!(t.usage.unwrap().prompt_tokens, 5);

        sup.load("whisper").await.unwrap();
        let r = TranscribeRequest::new(vec![7; 10], "mp3").with_model("whisper").with_language("en").with_prompt("Bragi").with_timestamps(true);
        let t = pool.transcribe(r, &cancel).await.unwrap();
        assert_eq!(t.transcript.text, "heard 10 bytes about Bragi");
        assert_eq!((t.transcript.language.as_deref(), t.transcript.duration_ms), (Some("en"), Some(2000)));
        let seg: Vec<(u64, u64, &str)> = t.transcript.segments.iter().map(|s| (s.start_ms, s.end_ms, s.text.as_str())).collect();
        assert_eq!(seg, vec![(0, 1000, "heard"), (1000, 2000, "audio.mp3")]);
        let plain = pool.transcribe(TranscribeRequest::new(vec![1, 2], "wav").with_model("whisper"), &cancel).await.unwrap();
        assert_eq!((plain.transcript.text.as_str(), plain.transcript.segments.len(), plain.transcript.duration_ms), ("heard 2 bytes", 0, None));

        // A model that doesn't transcribe here, or isn't here.
        sup.load("chat").await.unwrap();
        for id in ["chat", "deaf", "embed", "mlx"] {
            let e = pool.transcribe(TranscribeRequest::new(clip.clone(), "wav").with_model(id), &cancel).await.unwrap_err();
            assert!(e.to_string().contains("does not transcribe"), "{id}: {e:?}");
            let e = sup.transcribe(id, &TranscribeRequest::new(clip.clone(), "wav")).await.unwrap_err();
            assert!(matches!(&e, RemoteError::Unsupported { message } if message.contains("does not transcribe")), "{id}: {e:?}");
        }
        let e = pool.transcribe(TranscribeRequest::new(clip.clone(), "wav").with_model("nobody"), &cancel).await.unwrap_err();
        assert!(e.to_string().contains("nobody"), "{e:?}");

        // Load on demand: a cold transcriber is started.
        sup.unload("voxtral").await.unwrap();
        sup.unload("whisper").await.unwrap();
        let lazy = Arc::new(ModelHost::new(sup.clone(), auth.clone()).with_load_on_demand(true));
        let pool = Pool::new(Arc::new(serve("lazy-node", lazy, Admission::new(2))), vec!["lazy-node".to_string()]);
        let t = pool.transcribe(TranscribeRequest::new(clip.clone(), "wav"), &cancel).await.unwrap();
        assert_eq!(t.model, "voxtral");
        assert_eq!(sup.state("voxtral"), Some(ModelState::Ready));

        // A node without a transcriber.
        let none = supervisor(vec![launch("chat", EngineKind::Llamacpp)]);
        let host = Arc::new(ModelHost::new(none.clone(), auth).with_load_on_demand(true));
        let pool = Pool::new(Arc::new(serve("plain", host, Admission::new(2))), vec!["plain".to_string()]);
        let e = pool.transcribe(TranscribeRequest::new(clip, "wav"), &cancel).await.unwrap_err();
        assert!(e.to_string().contains("transcription"), "{e:?}");
        sup.shutdown().await;
    })
}

/// A vLLM transcriber whose server refuses `verbose_json` is asked again with `json`, once; and a
/// launch's own environment reaches its engine and no other.
fn transcription_falls_back_to_json() {
    common::block_on(async {
        let tmp = tempfile::tempdir().unwrap();
        let log = |name: &str| tmp.path().join(name);
        let lines =
            |name: &str| -> Vec<String> { std::fs::read_to_string(log(name)).map(|t| t.lines().map(str::to_string).collect()).unwrap_or_default() };
        let env = |id: &str, refuse: &str, file: &str| {
            launch(id, EngineKind::Vllm)
                .with_transcribe(true)
                .with_env("WEIRDNET_MOCK_REFUSE_FORMAT", refuse)
                .with_env("WEIRDNET_MOCK_REQUEST_LOG", log(file).to_str().unwrap())
        };
        let sup = supervisor(vec![
            env("qwen-asr", "verbose", "qwen.log"),
            env("picky", "other", "picky.log"),
            env("whisper", "never", "whisper.log"),
            // No environment of its own: it must not see the others'.
            launch("bare", EngineKind::Vllm).with_transcribe(true),
        ]);
        for id in ["qwen-asr", "picky", "whisper", "bare"] {
            sup.load(id).await.unwrap();
        }
        let clip = wav(1500);
        let ask = |id: &'static str, timestamps: bool| {
            let sup = sup.clone();
            let r = TranscribeRequest::new(clip.clone(), "wav").with_language("en").with_timestamps(timestamps);
            async move { sup.transcribe(id, &r).await }
        };

        // A 400 naming verbose_json: one more request, with json. The text alone comes back,
        // with the duration from the clip and the language asked for.
        let (t, _) = ask("qwen-asr", true).await.unwrap();
        assert_eq!(lines("qwen.log"), ["verbose_json", "json"]);
        assert_eq!(t.text, format!("heard {} bytes", clip.len()));
        assert!(t.segments.is_empty());
        assert_eq!((t.language.as_deref(), t.duration_ms), (Some("en"), Some(1500)));

        // A 400 that doesn't name it is the caller's error, not retried.
        let e = ask("picky", true).await.unwrap_err();
        assert!(matches!(&e, RemoteError::BadRequest { message } if message.contains("too short")), "{e:?}");
        assert_eq!(lines("picky.log"), ["verbose_json"]);

        // Success at once: one request, with its segments.
        let (t, _) = ask("whisper", true).await.unwrap();
        assert_eq!(lines("whisper.log"), ["verbose_json"]);
        assert_eq!((t.segments.len(), t.duration_ms), (2, Some(2000)));

        // Plain json was never refused, so there is nothing to retry (and a refusing server
        // that is asked for json is fine).
        let (t, _) = ask("qwen-asr", false).await.unwrap();
        assert_eq!(lines("qwen.log"), ["verbose_json", "json", "json"]);
        assert_eq!((t.segments.len(), t.duration_ms), (0, None), "the answer is as the server gave it");

        // The environment is per launch: the bare one answers verbose_json and wrote no log.
        let (t, _) = ask("bare", true).await.unwrap();
        assert_eq!(t.segments.len(), 2);
        assert!(std::env::var_os("WEIRDNET_MOCK_REFUSE_FORMAT").is_none(), "the node's own environment is untouched");
        assert!(!log("bare.log").exists());

        // The node's own key can't be replaced through a launch.
        let e = sup.add_model(launch("sneaky", EngineKind::Vllm).with_env("VLLM_API_KEY", "x")).unwrap_err();
        assert!(matches!(&e, RemoteError::BadRequest { message } if message.contains("VLLM_API_KEY")), "{e:?}");
        sup.shutdown().await;
    })
}

/// What the mock engine was sent, read back from the audio it answered with (its samples are
/// the request body's JSON, after a 44-byte header for WAV).
fn sent(audio: &[u8], wav: bool) -> serde_json::Value {
    let body = if wav { &audio[44..] } else { audio };
    serde_json::from_slice(String::from_utf8_lossy(body).trim_end().as_bytes()).unwrap()
}

fn video_part(bytes: usize) -> ContentPart {
    ContentPart::video_bytes(&vec![7u8; bytes], "video/mp4")
}

fn ask_video(bytes: usize) -> Vec<Message> {
    vec![Message::user(vec![video_part(bytes), ContentPart::text("what happens")])]
}

fn native_video_reaches_vllm_and_is_refused_elsewhere() {
    common::block_on(async {
        let limits = MediaLimits::new().with_video_max_bytes(4096).with_video_max_seconds(60).with_video_frames_per_minute(120);
        let vl = launch("vl", EngineKind::Vllm).with_video(true).with_limits(limits);
        let gemma = launch("gemma", EngineKind::Llamacpp).with_mmproj("/models/mmproj-gemma.gguf").with_video(true);
        let mlx = launch("mlx", EngineKind::Mlx).with_video(true);
        let sup = supervisor(vec![vl, launch("vl-text", EngineKind::Vllm), gemma, mlx]);

        // Only vLLM with the operator's word reads video; the catalog says so with the limits.
        let status = sup.status();
        let row = |id: &str| status.iter().find(|r| r.id == id).unwrap().clone();
        assert!(row("vl").capabilities.unwrap().video);
        for id in ["vl-text", "gemma", "mlx"] {
            assert!(!row(id).capabilities.unwrap().video, "{id}");
        }
        let entry = row("vl").catalog_model(CatalogState::Loadable);
        assert_eq!((entry.purpose, entry.inputs), (Purpose::Chat, Modalities::new(true, false).with_video(true)));
        assert_eq!(
            (entry.limits.video_max_bytes, entry.limits.video_max_seconds, entry.limits.video_frames_per_minute),
            (Some(4096), Some(60), Some(120))
        );
        assert_eq!(entry.limits.video_frame_rate(), Some(2.0));
        assert!(!row("gemma").catalog_model(CatalogState::Loadable).inputs.video);
        let back: weirdnet_backends::ModelStatus = serde_json::from_str(&serde_json::to_string(&row("vl")).unwrap()).unwrap();
        assert_eq!(back, row("vl"));

        for id in ["vl", "vl-text", "gemma"] {
            sup.load(id).await.unwrap();
        }
        // vLLM gets the part as it came: `video_url` with the data: URL.
        let chunks = collect(&sup, "vl", &Request::messages(ask_video(100))).await;
        assert_eq!(text(&chunks), "Hello from vl! You said: what happens [1 video(s)]");
        // Over the known size: refused before the engine, naming the limit.
        let e = sup.chat("vl", &Request::messages(ask_video(5000))).await.err().unwrap();
        assert!(matches!(&e, RemoteError::BadRequest { message } if message.contains("video_max_bytes")), "{e:?}");
        // Elsewhere: Unsupported with the fallback, never sent.
        for id in ["vl-text", "gemma"] {
            let e = sup.chat(id, &Request::messages(ask_video(100))).await.err().unwrap();
            assert!(matches!(&e, RemoteError::Unsupported { message } if message.ends_with(VIDEO_FALLBACK)), "{id}: {e:?}");
        }

        // Through the model host and a pool.
        let auth: Arc<dyn Authorize> = Arc::new(|_: &Caller| Ok(()));
        let host = Arc::new(ModelHost::new(sup.clone(), auth).with_default("gemma"));
        let pool = Pool::new(Arc::new(serve("model-node", host, Admission::new(2))), vec!["model-node".to_string()]);
        let cancel = CancelToken::new();
        let a = pool.infer(Request::messages(ask_video(10)).with_model("vl"), &NoEvents, &cancel).await.unwrap();
        assert_eq!(a.text, "Hello from vl! You said: what happens [1 video(s)]");
        for req in [Request::messages(ask_video(10)).with_model("gemma"), Request::messages(ask_video(10))] {
            let e = pool.infer(req, &NoEvents, &cancel).await.unwrap_err();
            assert!(
                matches!(&e.error, RemoteError::Unsupported { message } | RemoteError::BadRequest { message } if message.contains("video") && message.contains(VIDEO_FALLBACK)),
                "{:?}",
                e.error
            );
        }
        sup.shutdown().await;
    })
}

fn speech_through_the_model_host() {
    common::block_on(async {
        let kokoro =
            ModelLaunch::new("kokoro-82m", EngineKind::Llamacpp, "/models/kokoro.gguf").with_mmproj("/models/mmproj-kokoro.gguf").with_speak(true);
        let custom = ModelLaunch::new("qwen3-tts-1.7b-customvoice", EngineKind::VllmOmni, "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice").with_speak(true);
        let base = ModelLaunch::new("qwen3-tts-0.6b-base", EngineKind::VllmOmni, "Qwen/Qwen3-TTS-12Hz-0.6B-Base").with_speak(true);
        let mute = launch("mute", EngineKind::Llamacpp).with_speak(true);
        let sup = supervisor(vec![kokoro, custom, base, mute, launch("chat", EngineKind::Llamacpp)]);

        // Before any load: purpose and the catalog entry's profile; a speaker serves nothing else.
        let status = sup.status();
        let row = |id: &str| status.iter().find(|r| r.id == id).unwrap().clone();
        assert_eq!(row("kokoro-82m").purpose(), Purpose::Speak);
        assert_eq!(row("kokoro-82m").capabilities.unwrap(), Capabilities::default().with_speak(true));
        assert_eq!((row("mute").purpose(), row("mute").speech.clone()), (Purpose::Chat, None), "llama.cpp needs the projector to speak");
        let cataloged = row("kokoro-82m").speech.unwrap();
        assert!(cataloged.presets.as_ref().unwrap().len() > 2 && cataloged.raw && cataloged.speed);
        let entry = row("qwen3-tts-1.7b-customvoice").catalog_model(CatalogState::Loadable);
        assert_eq!(entry.purpose, Purpose::Speak);
        assert!(entry.speech.as_ref().unwrap().instructions);
        assert!(row("chat").speech.is_none());
        let e = sup.load("mute").await.unwrap_err();
        assert!(e.to_string().contains("projector"), "{e:?}");

        // Loaded: what the engine reports wins over the catalog, the rest is kept.
        sup.load("kokoro-82m").await.unwrap();
        let p = sup.speech("kokoro-82m").unwrap();
        assert_eq!(p.presets, Some(vec!["af_heart".to_string(), "am_adam".to_string()]));
        assert_eq!((p.languages.clone(), p.sample_rate, p.raw), (Some(vec!["en-us".to_string(), "en-gb".to_string()]), Some(24_000), true));
        assert_eq!(p.formats, vec![AudioFormat::Wav, AudioFormat::Pcm16]);
        let kept = sup.measured_limits("kokoro-82m").unwrap().speech.unwrap();
        assert_eq!(kept.presets, Some(vec!["af_heart".to_string(), "am_adam".to_string()]), "the limits record carries the merged profile");
        assert_eq!(sup.status().iter().find(|r| r.id == "kokoro-82m").unwrap().catalog_model(CatalogState::Loadable).speech, Some(p.clone()));

        let auth: Arc<dyn Authorize> = Arc::new(|_: &Caller| Ok(()));
        let host = Arc::new(ModelHost::new(sup.clone(), auth.clone()));
        let pool = Pool::new(Arc::new(serve("model-node", host, Admission::new(2))), vec!["model-node".to_string()]);
        let cancel = CancelToken::new();

        // llama-server, whole file: WAV with its header's rate and channels.
        let r = SpeakRequest::text("Hello").with_model("kokoro-82m").with_voice(Voice::preset("am_adam")).with_speed(1100).with_language("en-us");
        let s = pool.speak(r, &cancel).await.unwrap();
        assert_eq!((s.format, s.sample_rate, s.channels, s.model.as_str()), (AudioFormat::Wav, Some(24_000), Some(1), "kokoro-82m"));
        let body = sent(&s.audio, true);
        assert_eq!(body["voice"], "am_adam");
        assert_eq!((body["speed"].as_f64(), body["lang"].as_str(), body["response_format"].as_str()), (Some(1.1), Some("en-us"), Some("wav")));
        let usage = s.usage.unwrap();
        assert_eq!(usage.input_chars, 5);
        assert!(usage.audio_ms > 0);
        // Streamed PCM: the rate from the Content-Type.
        let r = SpeakRequest::text("Streamed words").with_model("kokoro-82m").with_format(AudioFormat::Pcm16).with_stream(true);
        let s = pool.speak(r, &cancel).await.unwrap();
        assert_eq!((s.format, s.sample_rate, s.channels), (AudioFormat::Pcm16, Some(24_000), Some(1)), "llama-server's pcm is mono");
        assert!(s.usage.unwrap().audio_ms > 0);
        let body = sent(&s.audio, false);
        assert_eq!((body["response_format"].as_str(), body["stream_format"].as_str()), (Some("pcm"), Some("audio")));
        // Streamed WAV: the header is read across pieces.
        let r = SpeakRequest::text("More").with_model("kokoro-82m").with_stream(true);
        let s = pool.speak(r, &cancel).await.unwrap();
        assert_eq!((s.sample_rate, s.channels), (Some(24_000), Some(1)));
        assert_eq!(sent(&s.audio, true)["input"], "More");

        // What the model lacks is a BadRequest naming it; a format another engine makes fails over.
        let e = pool.speak(SpeakRequest::text("hi").with_model("kokoro-82m").with_voice(Voice::preset("alloy")), &cancel).await.unwrap_err();
        assert!(
            matches!(&e, RemoteError::BadRequest { message } if message.contains("no preset voice `alloy`") && message.contains("am_adam")),
            "{e:?}"
        );
        let clone = Voice::clone_from(wav(1000), "wav", Some("the words".into()), true);
        let e = pool.speak(SpeakRequest::text("hi").with_model("kokoro-82m").with_voice(clone.clone()), &cancel).await.unwrap_err();
        assert!(matches!(&e, RemoteError::BadRequest { message } if message.contains("does not clone")), "{e:?}");
        let e = pool.speak(SpeakRequest::text("hi").with_model("kokoro-82m").with_format(AudioFormat::Mp3), &cancel).await.unwrap_err();
        assert!(e.to_string().contains("mp3"), "{e:?}");
        let e = sup.speak("kokoro-82m", &SpeakRequest::text("hi").with_format(AudioFormat::Mp3)).await.unwrap_err();
        assert!(matches!(&e, RemoteError::Unsupported { .. }), "{e:?}");
        let e = sup.speak("chat", &SpeakRequest::text("hi")).await.unwrap_err();
        assert!(matches!(&e, RemoteError::Unsupported { message } if message.contains("does not speak")), "{e:?}");
        // Engine failures.
        let e = sup.speak("kokoro-82m", &SpeakRequest::text("FAIL500")).await.unwrap_err();
        assert!(e.to_string().contains("synthesis crashed"), "{e:?}");
        let e = sup.speak("kokoro-82m", &SpeakRequest::text("BUSY")).await.unwrap_err();
        assert!(matches!(e, RemoteError::Busy), "{e:?}");

        // vLLM-Omni CustomVoice: voices from /v1/audio/voices, rate from the probe's header.
        sup.load("qwen3-tts-1.7b-customvoice").await.unwrap();
        let p = sup.speech("qwen3-tts-1.7b-customvoice").unwrap();
        assert_eq!((p.presets.clone(), p.sample_rate, p.instructions), (Some(vec!["vivian".to_string(), "ryan".to_string()]), Some(24_000), true));
        // With no model named, the loaded speaker that covers the request.
        let r = SpeakRequest::text("Hi there").with_voice(Voice::preset("vivian")).with_instructions("cheerful").with_stream(true);
        let s = pool.speak(r, &cancel).await.unwrap();
        assert_eq!((s.model.as_str(), s.sample_rate), ("qwen3-tts-1.7b-customvoice", Some(24_000)));
        let body = sent(&s.audio, true);
        assert_eq!(
            (body["task_type"].as_str(), body["voice"].as_str(), body["instructions"].as_str()),
            (Some("CustomVoice"), Some("vivian"), Some("cheerful"))
        );
        assert_eq!((body["stream"].as_bool(), body["stream_format"].as_str()), (Some(true), Some("audio")));
        let s =
            pool.speak(SpeakRequest::text("pcm please").with_voice(Voice::preset("ryan")).with_format(AudioFormat::Pcm16), &cancel).await.unwrap();
        assert_eq!((s.format, s.sample_rate, s.channels), (AudioFormat::Pcm16, Some(24_000), None), "x-audio-sample-rate; channels unknown");
        // The mock encodes WAV and PCM only: the engine's 400 comes back as a BadRequest.
        let e =
            pool.speak(SpeakRequest::text("hi").with_model("qwen3-tts-1.7b-customvoice").with_format(AudioFormat::Flac), &cancel).await.unwrap_err();
        assert!(matches!(&e, RemoteError::BadRequest { message } if message.contains("wav and pcm only")), "{e:?}");

        // vLLM-Omni Base: a clone goes as a data: URL with its transcript and a salt.
        sup.load("qwen3-tts-0.6b-base").await.unwrap();
        let s = pool.speak(SpeakRequest::text("In my voice").with_model("qwen3-tts-0.6b-base").with_voice(clone.clone()), &cancel).await.unwrap();
        let body = sent(&s.audio, true);
        assert!(body["ref_audio"].as_str().unwrap().starts_with("data:audio/wav;base64,UklGR"), "{body}");
        assert_eq!((body["ref_text"].as_str(), body["task_type"].as_str()), (Some("the words"), Some("Base")));
        assert_eq!(body["cache_salt"].as_str().unwrap().len(), 16);
        // A clone without consent never reaches a backend.
        let e = pool.speak(SpeakRequest::text("x").with_voice(Voice::clone_from(wav(10), "wav", None, false)), &cancel).await.unwrap_err();
        assert!(e.to_string().contains("consent"), "{e:?}");
        // No speaker covers a script.
        let e = pool.speak(SpeakRequest::script(vec![ScriptTurn::new(0, "a"), ScriptTurn::new(1, "b")]), &cancel).await.unwrap_err();
        assert!(e.to_string().contains("multi-speaker"), "{e:?}");

        // Load on demand: a cold speaker is started.
        sup.unload("kokoro-82m").await.unwrap();
        let lazy = Arc::new(ModelHost::new(sup.clone(), auth.clone()).with_load_on_demand(true));
        let lazy_pool = Pool::new(Arc::new(serve("lazy-node", lazy, Admission::new(2))), vec!["lazy-node".to_string()]);
        let s = lazy_pool.speak(SpeakRequest::text("wake").with_model("kokoro-82m"), &cancel).await.unwrap();
        assert_eq!(s.model, "kokoro-82m");
        assert_eq!(sup.state("kokoro-82m"), Some(ModelState::Ready));
        sup.shutdown().await;

        // The operator narrows what the engine reports, and can't widen it.
        let narrowed = ModelLaunch::new("kokoro-82m", EngineKind::Llamacpp, "/models/kokoro.gguf")
            .with_mmproj("/models/mmproj-kokoro.gguf")
            .with_speak(true)
            .with_speech(SpeechProfile::new().with_presets(vec!["am_adam".into()]).with_max_input_chars(10));
        let sup = supervisor(vec![narrowed.clone()]);
        sup.load("kokoro-82m").await.unwrap();
        let p = sup.speech("kokoro-82m").unwrap();
        assert_eq!((p.presets, p.max_input_chars), (Some(vec!["am_adam".to_string()]), Some(10)));
        let e = sup.speak("kokoro-82m", &SpeakRequest::text("far more than ten characters")).await.unwrap_err();
        assert!(matches!(&e, RemoteError::BadRequest { message } if message.contains("at most 10 characters")), "{e:?}");
        let e = sup.speak("kokoro-82m", &SpeakRequest::text("hi").with_voice(Voice::preset("af_heart"))).await.unwrap_err();
        assert!(e.to_string().contains("af_heart"), "{e:?}");
        // Checked against the catalog entry (found by id) before anything else.
        let wide = narrowed.clone().with_speech(SpeechProfile::new().with_presets(vec!["alloy".into()]));
        let e = sup.add_model(wide).unwrap_err();
        assert!(e.to_string().contains("widen"), "{e:?}");
        sup.shutdown().await;

        // A node without a speaker.
        let none = supervisor(vec![launch("chat", EngineKind::Llamacpp)]);
        let host = Arc::new(ModelHost::new(none.clone(), auth).with_load_on_demand(true));
        let pool = Pool::new(Arc::new(serve("plain", host, Admission::new(2))), vec!["plain".to_string()]);
        let e = pool.speak(SpeakRequest::text("hi"), &cancel).await.unwrap_err();
        assert!(e.to_string().contains("speech"), "{e:?}");
    })
}

fn main() {
    common::main(&[
        ("measured_limits_reach_status_and_catalog", measured_limits_reach_status_and_catalog as fn()),
        ("transcription_through_the_model_host", transcription_through_the_model_host as fn()),
        ("transcription_falls_back_to_json", transcription_falls_back_to_json as fn()),
        ("native_video_reaches_vllm_and_is_refused_elsewhere", native_video_reaches_vllm_and_is_refused_elsewhere as fn()),
        ("speech_through_the_model_host", speech_through_the_model_host as fn()),
        ("lora_adapters_on_a_base", lora_adapters_on_a_base as fn()),
        ("live_adapter_changes", live_adapter_changes),
        ("mlx_behind_its_proxy", mlx_behind_its_proxy as fn()),
        ("chat_reasoning_tools_prefix_completion_and_embeddings", chat_reasoning_tools_prefix_completion_and_embeddings as fn()),
        ("swap_groups_and_idle_unload", swap_groups_and_idle_unload as fn()),
        ("a_reservation_stops_every_engine_and_starts_none", a_reservation_stops_every_engine_and_starts_none as fn()),
        ("models_added_and_removed_at_run_time", models_added_and_removed_at_run_time as fn()),
        ("wraps_a_loopback_server_and_refuses_others", wraps_a_loopback_server_and_refuses_others as fn()),
        #[cfg(unix)]
        ("crash_restarts_then_crash_loop", crash_restarts_then_crash_loop as fn()),
        ("raw_infer2_through_the_model_host", raw_infer2_through_the_model_host as fn()),
        ("a_taken_port_is_retried_on_another", a_taken_port_is_retried_on_another as fn()),
        ("images_and_audio_reach_llama_server_with_a_projector", images_and_audio_reach_llama_server_with_a_projector as fn()),
    ]);
}
