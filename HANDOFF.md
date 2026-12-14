# Handoff

Running log for [weirdnet-backends](https://github.com/WeirdBrains/weirdnet-backends), newest first. Shared rules: the collective `AGENTS.md` and this repo's [AGENTS.md](AGENTS.md).

## 2026-12-14: v0.5.0 released

- What changed: released v0.5.0 with the release tool from [ced9d1c](https://github.com/WeirdBrains/weirdnet-backends/commit/ced9d1c137fef363163ee444501d8e65066d3333): release commit [1ed167c](https://github.com/WeirdBrains/weirdnet-backends/commit/1ed167c108de4f85a57e3b0d3f7781d59c7c1af9), tag [v0.5.0](https://github.com/WeirdBrains/weirdnet-backends/releases/tag/v0.5.0), on [crates.io](https://crates.io/crates/weirdnet-backends/0.5.0) and [docs.rs](https://docs.rs/weirdnet-backends/0.5.0).
- Checks run: the release tool checks before the commit; CI on the release commit passed (CI run 49378645323).
- Not tested: live networks and devices.
- What's left and next: nothing for this release; the Weirdnet site lists v0.5.0.

## 2026-12-14: weirdnet-net 0.9 (release 0.5.0)

- What changed: weirdnet-agent 0.5.14 → 0.6.0, weirdnet-model 0.5.5 → 0.6.0, weirdnet-net 0.8.0 → 0.9.0 and weirdnet-sync `>=0.5, <0.9` → 0.9.0; CI no longer tests against weirdnet-sync 0.5 and 0.7 (they run on weirdnet-net 0.8); the README names weirdnet-agent 0.6. No library code changes. Commit: the one that adds this entry.
- Checks run: `cargo fmt --check`, `cargo clippy --locked --all-targets --all-features -- -D warnings`, `cargo test --locked --all-features` and `cargo test --locked`, against the published weirdnet-net 0.9 crates.
- Not tested: live networks and devices.
- What's left and next: release v0.5.0 with the release tool from this commit once CI is green, then update the version on the Weirdnet site.

## 2026-12-06: released 0.4.16 (refuse an unresolved stored voice)

What changed: a speech request whose voice is `Voice::Stored` ([weirdnet-agent 0.5.14](https://crates.io/crates/weirdnet-agent/0.5.14)), or a voice kind this version does not know, is a 400 naming the model ([`1394f5b`](https://github.com/WeirdBrains/weirdnet-backends/commit/1394f5ba3c600260d428260d1aa6a937c8d4d02d)). The node resolves a stored voice into a clip before the engine is called; before, `speak::put` ignored the unknown voice and the engine spoke in its default voice. The `weirdnet-agent` requirement is now 0.5.14. No public API changed. Release commit [`2caf85e`](https://github.com/WeirdBrains/weirdnet-backends/commit/2caf85e7b2cb272729641b9c993da1040c1b3f6b) (main CI [47665403346](https://github.com/WeirdBrains/weirdnet-backends/actions/runs/47665403346) green on Linux and Windows), tag [`v0.4.16`](https://github.com/WeirdBrains/weirdnet-backends/tree/v0.4.16), on [crates.io](https://crates.io/crates/weirdnet-backends/0.4.16), docs on [docs.rs](https://docs.rs/weirdnet-backends/0.4.16), cut with `scripts/weirdnet_release.py cut --patch`.

Release basis: additive patch (`cargo semver-checks --all-features` against 0.4.15: 202 checks pass, no semver update required). Publishing needs no confirmation (m3talsmith: "Don't ask about publishing").

Checks run: fmt, clippy `-D warnings` (all targets, all features), `cargo test --all-features` (81 unit tests, including the new stored-voice refusal on vLLM-Omni and llama.cpp, whole and per speaker), `cargo doc -D warnings`, `cargo semver-checks`, the release script's checks and `cargo publish` verification. The first CI run of `ee991db` failed once in the `weirdnet-sync` 0.5 job (test exit 101); it did not reproduce in five local runs on that dependency set, and the rerun on `6f670ed` was green.

Not tested: a live engine.

What's left and next: Ymir adopts weirdnet-agent 0.5.14, weirdnet-openai 0.2.6 and weirdnet-backends 0.4.16.

## 2026-12-02: released 0.4.15 (transcribe json fallback, per-model environment)

What changed: the entry below, released with `scripts/weirdnet_release.py cut --patch` from `10b23f0` (the `--no-ff` merge of branch `transcribe-json-env`, [`8723c34`](https://github.com/WeirdBrains/weirdnet-backends/commit/8723c34); main CI 46875990275 green on Linux and Windows). Release commit [`5bd85b1`](https://github.com/WeirdBrains/weirdnet-backends/commit/5bd85b1) (CI 46877267905 green), tag [`v0.4.15`](https://github.com/WeirdBrains/weirdnet-backends/tree/v0.4.15), published by the same run: [crates.io](https://crates.io/crates/weirdnet-backends/0.4.15), [docs.rs](https://docs.rs/weirdnet-backends/0.4.15). The site's [backends page](https://net.weirdbrains.com/crates/backends) shows 0.4.15.

Release basis: additive 0.4.x patch release (`cargo semver-checks` against 0.4.14, default and all features: no semver update required; `ModelLaunch` is `#[non_exhaustive]`). The `weirdnet-model` requirement stays `0.5.5` (0.5.6 isn't needed).

Checks run: the release script's checks and `cargo publish` verification, CI on the merge and the release commit; the rest is in the entry below.

Next: Ymir sets `ModelLaunch::with_env("VLLM_USE_RUST_FRONTEND", "0")` on its Qwen3-ASR transcriber and pins `=0.4.15`; Bragi's bridge picks the fallback up with the new version.

## 2026-12-02: transcribe json fallback and per-model environment (for 0.4.15)

What changed, requested by the Ymir team for Qwen3-ASR (and Bragi's bridge, which doesn't go through Ymir):
- `Supervisor::transcribe` on vLLM: a 400 whose message names `verbose_json` is retried once with `response_format=json` (no `timestamp_granularities`). The transcript is the text alone (no segments); `duration_ms` comes from a WAV clip's header and `language` from the request when the server says neither. Other 400s, other errors, and requests that didn't ask for timestamps are not retried. A first-time success still sends one request, and its result is unchanged. `Transcript` is `weirdnet-agent`'s type, untouched.
- `ModelLaunch::with_env(name, value)` / `with_envs(iter)`, the `ModelLaunch::env` field (`LaunchEnv`, a name-to-value map with a `Debug` that shows names only) and `ModelLaunch::check_env`. `EngineConfig::command` sets them on that launch's command before the variables the node sets (the API key), for every engine. `ModelLaunch` is `#[non_exhaustive]`, so the new field is additive; the field is skipped when empty, so serialized launches are unchanged. `add_model` and the load path refuse an invalid name or value and `LLAMA_API_KEY` / `VLLM_API_KEY`.
Commit SHA: see the commit that adds this entry.

Checks run: `cargo fmt --check`; `cargo clippy --locked --all-targets -D warnings` (default and all features); `cargo test --locked` default, `--all-features` and `--no-default-features`; `cargo doc --no-deps --all-features` with `-D warnings`; `cargo semver-checks` against 0.4.14 (default and all features): no semver update required. New tests: `engine::tests` (`a_launch_carries_its_own_environment`: empty by default, reaches the command on every engine and no other launch's, serde and `Debug`; `launch_environment_checks`), `transcribe::tests` (the refusal match and the plain-json fill-in), `tests/adapters.rs` `transcription_falls_back_to_json` (mock vLLM that refuses `verbose_json` naming it: two requests, `verbose_json` then `json`; refusing without naming it: one request, error returned; success first time: one request; the variables reach only the launches that set them).

Not tested: a real Qwen3-ASR server or a real `VLLM_USE_RUST_FRONTEND` effect (the mock engine records the request format and the environment it was started with); the weirdnet-sync 0.5 and 0.7 jobs locally (CI runs them); macOS.

What's left and next: release 0.4.15, then the site's backends page; Ymir sets `with_env("VLLM_USE_RUST_FRONTEND", "0")` on the transcriber and bumps its pin.

## 2026-11-29: released 0.4.14 (NodeService::group_lost)

What changed: `NodeService::group_lost(group) -> bool` drops a group from the node's Capability record (and touches it) when a member's own group processes die, so a coordinator watching the record sees a remote Ray worker or vLLM die, not only a lost node. For Ymir 0.26.0's pooled models. Branch `group-lost`, merged `--no-ff` in `cee5d0e` (main CI 46294821877 green on rerun: the first attempt failed only in the "weirdnet-sync 0.7" job on the existing `tests/node.rs:405` fence-restart retry, "streams are accepted already", unrelated), then `scripts/weirdnet_release.py cut --patch` on alien-blue: release commit `737ffe9`, tag `v0.4.14`, published to crates.io.

Next: Ymir 0.26.0 pins `=0.4.14`. The node.rs:405 restart wait (100 x 50 ms) is tight on a slow runner; widen it if it flakes again.

## 2026-11-29: released 0.4.13 (keep-warm countdown in ModelStatus)

What changed: `ModelStatus::keep_warm_secs` (the model's `idle_ttl`) and `ModelStatus::unload_in_secs` (a ready model with nothing in flight: seconds before `reap_idle` stops it), both skipped when unset. For Ymir 0.25.0's keep-warm display (`ymirctl status`). Branch `keep-warm-status` (145878f), merged `--no-ff` in `0bd4f4f` (CI 46278502949 green), then `scripts/weirdnet_release.py --patch`: release commit [`d885cbb`](https://github.com/WeirdBrains/weirdnet-backends/commit/d885cbb), tag [`v0.4.13`](https://github.com/WeirdBrains/weirdnet-backends/tree/v0.4.13), [crates.io](https://crates.io/crates/weirdnet-backends/0.4.13), [GitHub release](https://github.com/WeirdBrains/weirdnet-backends/releases/tag/v0.4.13).

Next: Ymir 0.25.0 pins 0.4.13.

## 2026-11-29: released 0.4.12 (vLLM video models take images; Qwen-VL image cost)

What changed: a vLLM model marked `video` is published with `vision = true`, and the image cost of Qwen-VL models served from a Hugging Face directory is read from `preprocessor_config.json` (`image_patch` = patch × merge, `image_tokens` = max_pixels / patch², `--mm-processor-kwargs` `max_pixels` wins), at load and from the directory before the first load. Found in the Bragi/Ymir video run: qwen3-vl-8b on vLLM had `vision = false` and no image cost, so Bragi refused to attach video. Branch `vllm-vl-image-cost` ([`a3be518`](https://github.com/WeirdBrains/weirdnet-backends/commit/a3be518)), merged `--no-ff` in `cf4ee48` (CI 46275778414 green), then `scripts/weirdnet_release.py --patch`: release commit [`22acf1a`](https://github.com/WeirdBrains/weirdnet-backends/commit/22acf1a), tag [`v0.4.12`](https://github.com/WeirdBrains/weirdnet-backends/tree/v0.4.12), [crates.io](https://crates.io/crates/weirdnet-backends/0.4.12), [GitHub release](https://github.com/WeirdBrains/weirdnet-backends/releases/tag/v0.4.12).

Checks run: unit tests (`a_qwen_vl_model_on_vllm_reports_its_image_cost`, the video capability test now expects vision), the release script's checks, CI on the merge. Not tested: a live vLLM load (the figures come from the processor file, checked against Qwen3-VL-8B-Instruct's and Qwen2.5-VL-7B's published configs).

Next: Ymir 0.25.0 pins 0.4.12. The site's backends page still shows 0.4.11.

## 2026-11-28: released 0.4.11 (placement-lease fencing)

What changed: the 0.4.11 notes in [CHANGELOG.md](CHANGELOG.md) cut down to summary-level bullets (branch `release-notes-0.4.11`, commit [`0688fc1`](https://github.com/WeirdBrains/weirdnet-backends/commit/0688fc1f78c5f5197f2fe91e5d3268f87ed10232), merged with `--no-ff` in [`10fb21d`](https://github.com/WeirdBrains/weirdnet-backends/commit/10fb21dec1197e63ef1193689e71c7da9f26f36a), CI green), then `scripts/weirdnet_release.py cut --patch` from `10fb21d`. Release commit [`49c9be2`](https://github.com/WeirdBrains/weirdnet-backends/commit/49c9be2671d6bd2c85915f35ee9c6392793f8b9b) (CI green), tag [`v0.4.11`](https://github.com/WeirdBrains/weirdnet-backends/tree/v0.4.11), published by the same run on [crates.io](https://crates.io/crates/weirdnet-backends/0.4.11) ([docs.rs](https://docs.rs/weirdnet-backends/0.4.11)), and a [GitHub release](https://github.com/WeirdBrains/weirdnet-backends/releases/tag/v0.4.11) with the changelog notes (the first GitHub release for this crate; earlier versions have tags only). The site's [backends page](https://net.weirdbrains.com/crates/backends) shows 0.4.11.

Release basis: additive 0.4.x patch release for [Ymir](https://github.com/WeirdBrains/ymir) M6 (`cargo semver-checks` against 0.4.10: no semver update required, from the entry below).

Checks run: the release script's checks (fmt, clippy all features, test all features, doc with `-D warnings`), CI on the release commit, `cargo publish` verification.

Not tested: as below.

What's left and next: Ymir sends `load_fenced`/`unload_fenced` from the `ymir.scheduler` lease holder and serves with `with_fence_file` (Ymir branch `m6-node-fencing`).

## 2026-11-27: placement-lease fencing on the model node (for 0.4.11)

What changed: model-node fencing for [Ymir](https://github.com/WeirdBrains/ymir) M6 placement, requested by Ymir's team. Additive on 0.4.x.
- `fence` module (no feature): `Fence { lease, term }`, `FenceGuard` (per lease name, the highest term seen; `check`, `seen`, `leases`, `export`/`import`, `load`/`save` with an atomic write) and `FenceRefusal` (`Stale { lease, term, seen }`, `Required`), which travels as `RemoteError::Refused` with a fixed message (`stale fence: lease=NAME term=N seen=M`, `fence required: ...`) and reads back with `FenceRefusal::from_error`, so callers can stop instead of retrying.
- node/1: `Command::LoadFenced` / `UnloadFenced` (`#[non_exhaustive]` variants; `Command::load_fenced`, `unload_fenced`, `fence`), `NodeClient::load_fenced` / `unload_fenced`. The fence is checked before anything loads or unloads; a stale term leaves the model as it is. `NodeService::with_fence_guard`, `with_fence_file`, `with_fence_required`, `fence_guard`; `Capability::fencing` / `fence_required`.
- Policy: every 0.4.11 node checks fenced commands (from an in-memory guard unless `with_fence_file` or `with_fence_guard`). Unfenced `Load`/`Unload` run as before unless `with_fence_required(true)`. A fenced command with a bad lease name is a `BadRequest`. When the guard file can't be saved, a newer term is refused (`Failed`) and not recorded.
- Design notes: fields on `Command::Load`/`Unload` would have been a semver break (public struct variants; `cargo semver-checks` `enum_struct_variant_field_added`) and old nodes would silently ignore them, so fenced commands are new variants that nodes before 0.4.11 fail. The guard mirrors `weirdnet_sync::FenceGuard` (same rule, same CBOR bytes) instead of using it, because that type needs weirdnet-sync 0.8 while this crate and weirdnet-agent accept `>=0.5, <0.9` and Ymir's lock is on 0.7.1. Ymir's `docs/DESIGN.md` has no model-node fencing section; the scheduler-lease placement text ("Who decides what", "Cloud-wide swap and placement") is what this follows.
- Wire note: unfenced `Load`/`Unload` are the same CBOR bytes as 0.4.10 (tested); records gain `fencing` (and `fence_required` when on), which older readers ignore.
Commit SHA: see the commit that adds this entry.

Checks run: `cargo fmt --check`; `cargo clippy --all-targets -D warnings` (default, all features, no default features); `cargo test` default (51 unit, 16 adapter), `--all-features` (76 unit, 16 adapter, 3 node; also with weirdnet-sync 0.7.1) and `--no-default-features`; `cargo doc --no-deps --all-features` with `-D warnings`; `cargo package --locked`; `cargo semver-checks` against 0.4.10 (default and all features): no semver update required. New tests: `fence::tests` (terms per lease, saved bytes equal to weirdnet-sync 0.8's `FenceGuard::export` (fixed bytes, since CI also builds against weirdnet-sync 0.5 and 0.7), save/load across a restart, refusals through the wire, lease names), `node::tests` (wire bytes old and new, an old node failing fenced commands, records, stale refusal on Load and Unload, required fence, fence file across restarts and a failed save), `tests/node.rs` `node1_fencing` (two holders against a mock engine over in-process Weirdnet: stale Load and Unload refused with the model untouched, independent lease names, a restarted service keeping term 2 and requiring a fence).

Not tested: real placement by Ymir over a network; macOS (CI covers Linux and Windows). `cargo doc --no-deps` with default features and `-D warnings` fails on an existing link to `models::WritePolicy` in the crate docs (the module is behind `node`); it predates this change and the release check documents all features.

What's left and next: release 0.4.11; the site's backends page; Ymir wiring (send `load_fenced`/`unload_fenced` from the placement lease holder to nodes whose record says `fencing`, stop on `FenceRefusal`, and a `with_fence_file` path on model nodes).

## 2026-11-27: released 0.4.10 (native video and speech out)

What changed: `scripts/weirdnet_release.py cut --patch` from [`316d9f4`](https://github.com/WeirdBrains/weirdnet-backends/commit/316d9f486f76b31c3003de58c6db1be7ba3f4dca) (CI green, Linux and Windows). Release commit [`73499f5`](https://github.com/WeirdBrains/weirdnet-backends/commit/73499f5f16cdc4c2c2699ec5667b341a43ebc6cb) (CI green), tag [`v0.4.10`](https://github.com/WeirdBrains/weirdnet-backends/tree/v0.4.10), published by the same run: on [crates.io](https://crates.io/crates/weirdnet-backends/0.4.10), docs on [docs.rs](https://docs.rs/weirdnet-backends/0.4.10). The site is updated on [net.weirdbrains.com](https://net.weirdbrains.com/crates/backends).

Release basis: the requested additive 0.4.x patch release for Bragi and Ymir. `cargo semver-checks` against 0.4.9 (default and all features): no semver update required.

Checks run: the release script's checks (fmt, clippy all features, test all features, doc with `-D warnings`), CI on the release commit and `cargo publish` verification; the rest is in the entry below.

Not tested: as below.

What's left and next: Bragi native-video routing; Ymir's TTS route and video wiring on 0.4.10.

## 2026-11-27: native video and speech out (for 0.4.10)

What changed: [Bragi](https://github.com/WeirdBrains/bragi) and [Ymir](https://github.com/WeirdBrains/ymir) support for native video and Ymir's speech output (Ymir `docs/design/audio.md`, "weirdnet-backends (0.4.10)"; `docs/design/video.md`), on [weirdnet-agent](https://crates.io/crates/weirdnet-agent/0.5.11) 0.5.11 and [weirdnet-model](https://crates.io/crates/weirdnet-model/0.5.5) 0.5.5. Additive only (`cargo semver-checks` against 0.4.9: no semver update required).
- Native video: `ModelLaunch::video` / `with_video` (operator-declared, vLLM only), `Capabilities::video` / `with_video`, `inputs().video`, the video `MediaLimits` in capability records and catalog entries. `video_url` parts reach vLLM unchanged; llama.cpp, MLX-LM and unmarked models refuse them as `Unsupported` with `VIDEO_FALLBACK` (frames instead), and a clip over `video_max_bytes` is a `BadRequest`.
- Speech out: `EngineKind::VllmOmni` (`vllm serve MODEL --omni`; probe, launch, `EngineKind::install_hint`, `parse`, `supported`, `program`; `EngineConfig::vllm_omni`, `EngineConfig::version`), `Capabilities::speak`, `ModelLaunch::speak` / `speech` / `cataloged_speech` / `check_speech`, `ModelStatus::speech`, `Supervisor::speech`. The profile is the engine's report (llama-server `/props` voices; vLLM-Omni `/v1/audio/voices` and a probe's sample rate) `.or()` the GGUF headers `.or()` the weirdnet-model catalog entry, narrowed by the operator, and kept in `LimitsRecord::speech`. `Supervisor::speak` with the llama-server and vLLM-Omni `/v1/audio/speech` adapters (voice, design, instructions, inline clone with `cache_salt`, scripts, raw, speed, language, seed, format, whole or streamed audio, engine errors), and `ModelHost` `open_speak` with `EngineModel` as `SpeakBackend`, like transcription.
- Wire note: a capability record with `"engine":"vllm-omni"` is new; nodes on 0.4.9 or older don't know that engine name.
Commit SHA: see the commit that adds this entry.

Checks run: `cargo fmt --check`; `cargo clippy --all-targets -D warnings` (default and all features); `cargo test` default, `--all-features` (66 unit, 16 adapter and 2 node tests) and `--no-default-features`; `cargo doc --no-deps` with `-D warnings`; `cargo package --locked`; `cargo semver-checks` against 0.4.9. New tests: engine names and capabilities (vLLM-Omni, speakers speak only, video on the operator's word), video parts through `chat_body`, speech bodies for both engines, script tags, WAV and header parsing; mock-engine runs for video through a pool (vLLM yes; llama.cpp, unmarked and oversize refused) and for speech through `ModelHost` (cataloged and reported profiles, the limits record, whole, streamed and PCM audio, `BadRequest`s, format `Unsupported`, engine 500/503, Qwen3-TTS CustomVoice and Base cloning, consent, scripts, load on demand, operator narrowing, widening refused, a node without a speaker).

Not tested: no real llama-server TTS, vLLM-Omni or vLLM video model (the mock engine stands in, following the documented request shapes); real speech GGUF headers through `limits::measure`; macOS (CI covers Linux and Windows). `models::upload::tests::writes_are_refused_with_stable_reasons` failed once under a parallel full run (`Busy`) and passed on rerun; it predates this change.

What's left and next: release 0.4.10; the site's backends page; Bragi and Ymir wiring (video routing, the TTS route).

## 2026-11-26: released 0.4.9 (measured limits and transcription)

What changed: `scripts/weirdnet_release.py cut --patch --skip-crates` from [`d3ceb15`](https://github.com/WeirdBrains/weirdnet-backends/commit/d3ceb154dabab2df0cd453a92c6078d1e9e62745) (CI green, Linux and Windows). Release commit [`c820a8c`](https://github.com/WeirdBrains/weirdnet-backends/commit/c820a8cf2b59414565e4007e52351b09ed58c506) (CI green), tag [`v0.4.9`](https://github.com/WeirdBrains/weirdnet-backends/tree/v0.4.9), then `scripts/weirdnet_release.py crates --tag v0.4.9`: on [crates.io](https://crates.io/crates/weirdnet-backends/0.4.9), docs on [docs.rs](https://docs.rs/weirdnet-backends/0.4.9). The site is updated on [net.weirdbrains.com](https://net.weirdbrains.com/crates/backends).

Release basis: m3talsmith's standing approval for the video-upload work and additive Weirdnet patch releases. `cargo semver-checks` against 0.4.8 (default and all features): no semver update required.

Checks run: the release script's checks, CI on the release commit and `cargo publish` verification; the rest is in the entry below.

Not tested: as below.

What's left and next: Ymir Milestone 2 wiring (transcription route and measured limits).

## 2026-11-26: measured limits at load and transcription (for 0.4.9)

What changed: [Ymir](https://github.com/WeirdBrains/ymir) video Milestone 2 support (`docs/design/video.md`), on [weirdnet-agent](https://crates.io/crates/weirdnet-agent/0.5.8) 0.5.8 and [weirdnet-model](https://crates.io/crates/weirdnet-model/0.5.4) 0.5.4 (now with its `agent` feature).
- Measured limits: when a model loads (started or wrapped), the supervisor reads a llama.cpp model's GGUF and projector headers (`weirdnet_model::limits::measure`; `--image-max-tokens` in the engine's or model's extra arguments caps a size-dependent projector's per-image cost) and asks the engine for its context per sequence (llama-server `/props` `default_generation_settings.n_ctx`, vLLM `/v1/models` `max_model_len`). Capabilities carry `ModelLaunch::limits` (the operator's) over the measured ones, field by field; nothing is defaulted. New: `Supervisor::measured_limits(id) -> Option<LimitsRecord>`, `Supervisor::set_limits_store(Option<ModelStore>)` (keeps records next to the model files and reads them back, without the context, for models not measured yet; ignores a record taken with another projector), `ModelStatus::context_tokens` (preferred by `ModelStatus::apply_to` over the configured `context`). Changing the projector clears the measurement.
- Transcription: `ModelLaunch::transcribe` / `with_transcribe`, `Capabilities::transcribe` / `with_transcribe` (llama.cpp with a projector, vLLM; never MLX-LM or embedding models), `Capabilities::purpose(embedding)`, `ModelLaunch::purpose()`, `ModelStatus::purpose()` and `ModelStatus::catalog_model(state)` for catalog/1 `Purpose::Transcribe`. `Supervisor::transcribe(id, &TranscribeRequest) -> (Transcript, Option<Usage>)`: llama.cpp gets a greedy chat request with the clip as a base64 `input_audio` part and a transcript-only instruction (language and prompt included when given; duration from a PCM WAV header; no segments); vLLM gets `/v1/audio/transcriptions` (`verbose_json` with segments when timestamps are asked). `ModelHost` implements `InferHost::open_transcribe` (a named model must transcribe here, else `Unsupported`; with none named, the loaded transcriber first by id, or with load on demand the first by id; none is unavailable) and `EngineModel` is the `TranscribeBackend`.
Commit SHA: see the commit that adds this entry.

Checks run: `cargo fmt --check`; `cargo clippy --all-targets -D warnings` (default, all features, `node`); `cargo test` default (37 unit plus integration), `--all-features` (57 unit, 16 adapter and node tests) and `--no-default-features`; `cargo doc -D warnings`; `cargo package --locked`; `cargo semver-checks` against 0.4.8 (default and all features): no semver update required. New tests: flag parsing, header measurement with and without projector, context and `--image-max-tokens`, store records; WAV length, the chat request, OpenAI transcription answers; transcription role, purpose and wire compatibility; mock-engine runs for measured limits through status and catalog entries (operator over measured, unknown fields absent, vLLM `max_model_len`, store across a restart) and for transcription through a pool to llama.cpp and vLLM.

Not tested: no real llama-server, vLLM or Voxtral/Whisper model (the mock engine stands in); real `/props` output only as documented; macOS (CI covers Linux and Windows).

What's left and next: release 0.4.9; Ymir Milestone 2 wiring.

## 2026-11-26: released 0.4.8 (media and request limits)

What changed: release commit [`b7a6b65`](https://github.com/WeirdBrains/weirdnet-backends/commit/b7a6b654041f1cdb32d511c4117b8367eb95995a) (CI green), tag [`v0.4.8`](https://github.com/WeirdBrains/weirdnet-backends/tree/v0.4.8), then `scripts/weirdnet_release.py crates --tag v0.4.8`: on [crates.io](https://crates.io/crates/weirdnet-backends/0.4.8), docs on [docs.rs](https://docs.rs/weirdnet-backends/0.4.8). A scratch app with weirdnet-agent 0.5.7 (`pool`, `serve`, `jobs`), weirdnet-backends 0.4.8 (`node`), weirdnet-openai 0.2.4 and weirdnet-sync 0.8.5 builds and runs on weirdnet-net 0.8.2 and 0.8.3 with one copy of each weirdnet crate. The site is updated on [net.weirdbrains.com](https://net.weirdbrains.com).

Checks run: the release script's checks, CI on the release commit and `cargo publish` verification; the rest is in the entry below.

Not tested: as below.

What's left and next: nothing for this release.

## 2026-11-26: per-model media and request limits (for 0.4.8)

What changed: [`4f4188a`](https://github.com/WeirdBrains/weirdnet-backends/commit/4f4188a227bf3ee9af6be8f3e1ab2a152db2b4e5) adds `Capabilities::limits` (a [weirdnet-agent](https://crates.io/crates/weirdnet-agent) 0.5.7 `MediaLimits`) with `Capabilities::with_limits` and `Capabilities::apply_to(CatalogModel)`; `ModelLaunch::limits` and `ModelLaunch::with_limits` for limits the operator sets (carried into `ModelLaunch::capabilities`); `ModelStatus::limits()` and `ModelStatus::apply_to(CatalogModel)` (inputs, limits and the configured context window). `Capabilities::intersect` keeps the stricter limits, and a limit only one side knows. Unknown limits are left out of records, so capability records and launches look as before and older nodes read new ones. `weirdnet-agent` floor raised to 0.5.7.

Checks run: `cargo fmt --check`; `cargo clippy --all-targets -D warnings` (default and all features); `cargo test --all-features` (50 unit plus integration) and `--no-default-features` (30 unit plus integration); `cargo doc -D warnings`; `cargo semver-checks` against 0.4.7 (default and all features): no semver update required. New tests: limits through launches, capabilities and catalog entries; JSON and CBOR records with and without limits; 0.4.7-shaped `ModelStatus` rows.

Not tested: measuring limits at model load (projector token counts); no live nodes; macOS.

What's left and next: release 0.4.8; measured limits at load and video forwarding later.

## 2026-11-26: released 0.4.7 (upload switch, StoredEntry constructors)

What changed: released with `scripts/weirdnet_release.py --patch` from [`0c64ca5`](https://github.com/WeirdBrains/weirdnet-backends/commit/0c64ca5f6b40a7a40b73faee4724920dc7eb011b) (CI green, Linux and Windows). Release commit [`6c4eacd`](https://github.com/WeirdBrains/weirdnet-backends/commit/6c4eacdecfbc359b6ab826a03beb8845cb54eedd) (CI green), tag [`v0.4.7`](https://github.com/WeirdBrains/weirdnet-backends/tree/v0.4.7), on [crates.io](https://crates.io/crates/weirdnet-backends/0.4.7) and [docs.rs](https://docs.rs/weirdnet-backends/0.4.7).

Checks run: the release script's checks and `cargo publish` verification. The `weirdnet-sync` requirement is already `>=0.5, <0.9` and `weirdnet-agent = "0.5.5"` takes 0.5.6. A scratch app with weirdnet-backends 0.4.7 (`node`), [weirdnet-agent](https://crates.io/crates/weirdnet-agent/0.5.6) 0.5.6 (`pool`, `serve`, `jobs`), weirdnet-sync 0.8.2 and weirdnet-net `=0.8.2` builds, with one weirdnet-sync (0.8.2) in the tree.

Not tested: no live nodes; macOS.

What's left and next: nothing for this change.

## 2026-11-26: upload switch and StoredEntry constructors (for 0.4.7)

What changed: two additive requests from the [Ymir](https://github.com/WeirdBrains/ymir) upload work.
- `WritePolicy::uploads` (default `true`) with `WritePolicy::with_uploads(bool)`: when off, `ModelsCommand::Upload` is refused with `refusal::NOT_ALLOWED` ("uploads are off on this node") before anything is staged, while pulls (Hub and `Pull::from_peer`), `Remove` and `AbandonUpload` keep working. Before, only `auth` (all writes) or `max_upload = Some(0)` (reads as `too-big`) could stop uploads.
- `StoredEntry::from_model`, `from_adapter`, `from_projector`, `From<StoredModel | StoredAdapter | StoredProjector>`, `with_served(served_as, state)`, `with_base(base)` and `StoredEntry::list(&ModelStore)`, which lists a store as entries (not served) in the order `ModelsService::list` uses. `ModelsService::list` now builds on it. Callers no longer need serde to build entries.
Commit SHA: see the commit that adds this entry.

Checks run: `cargo fmt --check`; `cargo clippy --all-targets --all-features -D warnings`; `cargo test` (default) and `cargo test --all-features` (47 unit tests with the new `uploads_can_be_turned_off_alone` and `entries_are_built_and_listed_without_serde`); `RUSTDOCFLAGS=-D warnings cargo doc --no-deps --all-features`; `cargo semver-checks --all-features` against 0.4.6.

Not tested: no live nodes; macOS (CI covers Linux and Windows).

What's left and next: release 0.4.7.

## 2026-11-25: released 0.4.6 (weirdnet-sync 0.8)

What changed: released with `scripts/weirdnet_release.py --patch` from [`fca59b6`](https://github.com/WeirdBrains/weirdnet-backends/commit/fca59b6ef455b7c402b723a11d9d3f048b106557) (CI green, Linux and Windows). Release commit [`e1e5e06`](https://github.com/WeirdBrains/weirdnet-backends/commit/e1e5e0689ffe268e3d344753d5c1407e147c4cbe) (CI green), tag [`v0.4.6`](https://github.com/WeirdBrains/weirdnet-backends/tree/v0.4.6), on [crates.io](https://crates.io/crates/weirdnet-backends/0.4.6) and [docs.rs](https://docs.rs/weirdnet-backends/0.4.6).

Release basis: m3talsmith's 2026-11-25 decision to accept weirdnet-sync 0.8 here, under his standing rule of 2026-11-24 for additive Weirdnet patch releases. `cargo semver-checks --all-features` against 0.4.5: no semver update required.

Checks run: CI (including the sync 0.5.3 and 0.7.1 steps), the release script's checks and `cargo publish` verification. A scratch app using [weirdnet-openai](https://crates.io/crates/weirdnet-openai) 0.2.3, [weirdnet-semcache](https://crates.io/crates/weirdnet-semcache) 0.2.1, [weirdnet-alerts](https://crates.io/crates/weirdnet-alerts) 0.2.2 (`backends`), [weirdnet-model](https://crates.io/crates/weirdnet-model) 0.5.3 (`agent`), [weirdnet-mcp](https://crates.io/crates/weirdnet-mcp) 0.6.1 (`agent`), agent 0.5.5 and this release resolves to one weirdnet-sync 0.8.0 and builds.

Note for apps that stay on sync 0.7: a fresh resolve gives this crate 0.8.0 next to the app's 0.7.x (Cargo picks the newest version in a range across 0.x lines). Unify with `cargo update -p weirdnet-sync@0.8.0 --precise 0.7.1`; checked in the same scratch app.

Not tested: no live nodes on mixed sync versions.

What's left and next: nothing for this change.

## 2026-11-25: accept weirdnet-sync 0.8 (for 0.4.6)

What changed: the `weirdnet-sync` requirement (the `node` feature and the dev-dependency) widens from `>=0.5, <0.8` to `>=0.5, <0.9`, and `weirdnet-agent` goes from `0.5.2` to `0.5.5`, the first [weirdnet-agent](https://crates.io/crates/weirdnet-agent/0.5.5) that accepts sync 0.8 too. No code changes were needed. Cargo.lock now holds weirdnet-sync 0.8.0, weirdnet-net 0.8.2, weirdnet-keys 0.1.2 and weirdnet-agent 0.5.5 (the yanked sync 0.7.0, net 0.8.0 and keys 0.1.1 are gone). CI also tests sync 0.5.3 and 0.7.1. Commit SHA: see the commit that adds this entry.

Basis: m3talsmith decided on 2026-11-25 to widen the weirdnet-sync range in weirdnet-agent and weirdnet-backends to include 0.8, and his standing rule of 2026-11-24 covers additive Weirdnet patch releases. This is additive, so it ships as 0.4.6.

Checks run: `cargo fmt --check`; `cargo clippy --all-targets --all-features -D warnings` and `cargo test --all-features` against weirdnet-sync 0.8.0, 0.7.1 and 0.5.3 (the oldest version in range that is not yanked); `cargo test` with default and no default features; `cargo doc -D warnings`.

Not tested: sync 0.5.0 to 0.5.2 (yanked); no live nodes on mixed sync versions; Windows runs in CI only.

What's left and next: release 0.4.6.

## 2026-11-25: released 0.4.5

What changed: `v0.4.5` is out (release commit [`42e4256`](https://github.com/WeirdBrains/weirdnet-backends/commit/42e4256600426de30b3c3514030f3093b43fea1b), tag [v0.4.5](https://github.com/WeirdBrains/weirdnet-backends/releases/tag/v0.4.5), on [crates.io](https://crates.io/crates/weirdnet-backends/0.4.5) and [docs.rs](https://docs.rs/weirdnet-backends/0.4.5)). It ships the placement hooks ([`006922b`](https://github.com/WeirdBrains/weirdnet-backends/commit/006922b)) and model origin and license in capability records (merge [`7a543ab`](https://github.com/WeirdBrains/weirdnet-backends/commit/7a543ab)), both below. The release ran from the origin and license work; a second release run for the hooks lost the atomic push to it and published nothing. This entry records the release.

Release approval: m3talsmith's standing approval of additive Weirdnet patch releases once main is green (2026-11-24, 9:21 PM ET).

Checks run: CI green on `7a543ab`; `cargo semver-checks` against 0.4.4 on `7a543ab` (no semver update required); the release script's checks.

Not tested: as in the entries below.

What's left and next: Ymir moves to 0.4.5, replaces its own uploads protocol with `on_placed` and `with_node_info`, and reads origin and license from capability records.

## 2026-11-25: model origin and license in capability records (for 0.4.5)

What changed ([`a7d406a`](https://github.com/WeirdBrains/weirdnet-backends/commit/a7d406a7c6dfc072ce45bb4b42859c7addba3d28), branch `feat/model-origin`, merged to main with `--no-ff`): `ModelEntry::origin` and `ModelEntry::license` (`Option<String>`, serde default, left out of the record when unset) and `NodeService::set_model_origin(model, origin, license)`, which keeps the revision and quantization from `set_model_info` (whose signature is unchanged) and pushes a fresh record. Origins are the [weirdnet-model](https://crates.io/crates/weirdnet-model) 0.5.3 provenance ones (`hub`, `upload`, `train`), and licenses are SPDX ids or `unknown`. Asked for by [Ymir](https://github.com/WeirdBrains/ymir) so its catalog ([weirdnet-agent](https://crates.io/crates/weirdnet-agent) 0.5.4 `CatalogModel::origin`/`license`) can say where a model came from. `ModelEntry` is `#[non_exhaustive]`, so this is additive: a patch release, 0.4.5.

After merging main's placement hooks ([`006922b`](https://github.com/WeirdBrains/weirdnet-backends/commit/006922b)): `ModelsService::with_node_info` also calls `set_model_origin` with each placed entry's origin and license (`Placed::origin_and_license`: the provenance's, else `upload` or `hub` by how it arrived; a peer copy without provenance has none). Both ship together as 0.4.5.

Checks run: `cargo fmt --check`, `cargo build`, `cargo clippy --all-targets` with and without `--all-features` (`-D warnings`), `cargo test --all-features` (45 unit, 12 adapters, 2 node; `node_info_follows_placements` now checks the uploaded origin and license reach the record; the node/1 round trip now checks that records without an origin look as before, that `set_model_origin` reaches the signed record with the revision kept, that a reader shaped like a 0.4.4 record still reads it, and that `set_model_info` keeps the origin), `cargo doc --no-deps --all-features` with `-D warnings`, and `cargo semver-checks` against 0.4.4 (no semver update required).

Not tested: no live model node; Hub pulls and peer copies through `with_node_info` (same hook as uploads).

Release basis: m3talsmith's standing rule of 2026-11-24 allows additive Weirdnet patch releases without asking; minor bumps still need his OK.

What's left and next: release 0.4.5 once CI on main is green; Ymir copies `ModelEntry::origin`/`license` into its catalog entries (weirdnet-agent 0.5.4 `CatalogModel::with_origin`/`with_license`), and calls `set_model_origin` itself for models it configures outside models/1.
## 2026-11-25: placement hooks on ModelsService (0.4.5)

What changed (see [CHANGELOG.md](CHANGELOG.md) `Unreleased` and the README section "Uploading your own models"), asked for by Ymir so apps no longer need their own protocol to record uploads:

- `models/placed.rs`: `ModelsService::on_placed(impl Fn(&Placed) + Send + Sync + 'static)` (several hooks, run in order; `OnPlaced` is the stored `Arc<dyn Fn(&Placed) + Send + Sync>`). `Placed { entry: StoredEntry, pulled: Pulled, via: PlacedVia, serve_error: Option<RemoteError> }` with `id()`, `revision()`, `provenance()`, `served_as()` and `quant()`; `PlacedVia::{Upload, Peer { node }, Hub { repo }}`. Both are `#[non_exhaustive]`.
- Uploads and peer copies (so each `ModelsClient::replicate` target) fire once the files are imported, after serving, and also when serving then fails (`serve_error` set; the client still gets the error). Hub model and adapter pulls fire on success. Serving a `Fetch` places nothing and fires nothing. Hooks run before the client's answer; a panicking hook is caught.
- `ModelsService::with_node_info(Arc<NodeService>)`: a hook that calls `NodeService::set_model_info(served id or store id, revision, quant from a GGUF model's file name)` for entries with a revision; Hub pulls (no revision) leave the record alone. It uses this crate's own `NodeService`, so no new dependency, and does not depend on origin or license in weirdnet-agent's `set_model_info`.
- `finish` in `models/upload.rs` now serves through a separate `serve_imported`, so a placement whose serving fails is still reported.

Release approval: m3talsmith's standing approval (2026-11-24, 9:21 PM ET) covers additive Weirdnet patch releases once main is green; this ships as 0.4.5.

Checks run: the `release.toml` checks (fmt; clippy `-D warnings` and tests with `--all-features`; `cargo doc -D warnings`); `cargo semver-checks` against 0.4.4. New tests: hooks on an upload (entry, provenance, revision, quant, served id) and on the peer copy made by `replicate`, with a panicking hook alongside; adapter and projector placements; a projector placed on an embedding model, where serving fails and `serve_error` matches the client's error; Hub model pulls (served and not); `with_node_info` putting the revision and quantization in the capability record.

Not tested: hooks on a real `weirdnet-net` node and with Ymir's app; a Hub adapter pull's hook (same code path as the model pull).

What's left and next: release 0.4.5; Ymir can drop `/ymir/uploads/1` in favour of `on_placed` and `with_node_info`. A projector for an embedding or wrapped llama.cpp model passes the upload's early checks and only fails when served.

## 2026-11-24: release 0.4.4

What changed: release `v0.4.4` (tag [v0.4.4](https://github.com/WeirdBrains/weirdnet-backends/releases/tag/v0.4.4), the `release: v0.4.4` commit right after this entry). It ships the models/1 upload work below (`eecf197`) on weirdnet-model 0.5.3 to [crates.io](https://crates.io/crates/weirdnet-backends/0.4.4); docs at [docs.rs](https://docs.rs/weirdnet-backends/0.4.4).

Release approval: m3talsmith approved publishing 0.4.4 to crates.io once main is green (2026-11-24, 9:21 PM ET).

Checks run: CI green on `eecf197`; the release script's checks from [release.toml](release.toml) (fmt, clippy `-D warnings` and tests with `--all-features`, `cargo doc -D warnings`), then `cargo publish`.

Not tested: as in the entry below.

What's left and next: Ymir's app moves to weirdnet-backends 0.4.4 and weirdnet-model 0.5.3 for uploads.

## 2026-11-24: model uploads, peer copies and write policy in models/1 (0.4.4)

What changed (see [CHANGELOG.md](CHANGELOG.md) `Unreleased` and the README section "Uploading your own models"), the node side of the [model upload plan](https://github.com/WeirdBrains/ymir/blob/feature/model-upload-plan/docs/design/model-upload.md), on [weirdnet-model 0.5.3](https://crates.io/crates/weirdnet-model/0.5.3) from crates.io:

- `models/upload.rs`: `ModelsCommand::Upload` (`Upload` → `UploadReady` → `UploadFrame::Chunk` of at most 48 KiB → `Done` → `Uploaded`), resumable from parts staged outside the store (`with_staging`, default `<store>.uploads`; swept after `WritePolicy::part_ttl`, 7 days), `AbandonUpload`. Checks before bytes move (name, size, quota, free space, engine, base), on early bytes (GGUF and safetensors headers, at doubling thresholds; adapters against their base's architecture), and on `Done` (every SHA-256), then `ModelStore::import_files` and serving: models by layout with `add_model` when the node runs that engine, adapters with `add_adapter_live`, projectors with the new `Supervisor::set_projector_live`. The node always records the caller as `uploaded_by`.
- `ModelsCommand::Fetch`, `PullSource::Peer` / `Pull::from_peer` (`with_peer_dialer`) and `ModelsClient::replicate` for node-to-node copies, resuming like uploads; the provenance travels with the files.
- `WritePolicy` with its own `Authorize`, `max_upload`, `quota` and `KeepFree` (default the larger of 10% and 20 GiB); `Remove` follows it too. Refusals are `RemoteError::Refused` with a `reason: details` message (`refusal`, `refusal_reason`), so weirdnet-agent needed no change. `ModelsCommand::Disk` / `DiskReport`.
- `List`: provenance on every entry, safetensors and MLX models, projectors (`StoredEntry::projector`, `base` set to the model using it). `Pulled::revision` and `projector_for`.
- `ModelLaunch::mmproj` (`with_mmproj`): llama.cpp gets `--mmproj`, `capabilities()` reports vision, and a served model restarts on its next load when its projector changes.

Decisions: m3talsmith chose that any linked device may upload, so the default `WritePolicy` lets in any caller the service's `Authorize` admits (any linked or rostered device under `RosterAuth`); no any-of-roles helper was added to `RosterAuth` (weirdnet-sync device roles are already free-form app strings, and `with_auth` can check one). A second offer of the same files while one is in flight gets `Busy` rather than joining the first. The node does not set the capability record's revision itself: the app passes `Pulled::revision` to `NodeService::set_model_info`.

Release approval: m3talsmith approved publishing 0.4.4 to crates.io once main is green (2026-11-24, 9:21 PM ET), after weirdnet-model 0.5.3 ([v0.5.3](https://github.com/WeirdBrains/weirdnet-model/releases/tag/v0.5.3), published 2026-11-24).

Checks run: the `release.toml` checks (fmt; clippy `-D warnings` and tests with `--all-features`; `cargo doc -D warnings`); `cargo semver-checks` against 0.4.3. New tests over `MemoryDialer`: upload, resume after a dropped stream, serve and provenance in `List`; every refusal reason the node can reach (including a wrong hash and a write `Authorize`); early wrong-architecture refusal of an adapter; adapter and projector uploads served live; a safetensors model served on vLLM; a copy between two services with `replicate`; stale and abandoned parts; `--mmproj` and vision in capabilities.

Not tested: real engines with uploaded files (a real llama-server with `--mmproj`, vLLM with an uploaded safetensors folder, MLX-LM); uploads over a real `weirdnet-net` link and multi-GB files; disk-full during an upload; `no-space` through the network path (tested on the service).

What's left and next: release 0.4.4; Ymir's app wires the upload UI, `set_model_info` with `Pulled::revision`, and its write policy.

## 2026-11-24: released 0.4.3

What changed: Released with `scripts/weirdnet_release.py` (the reserve command was approved by Michael, 2026-11-24). Release commit [`cbd2a19`](https://github.com/WeirdBrains/weirdnet-backends/commit/cbd2a19), tag [`v0.4.3`](https://github.com/WeirdBrains/weirdnet-backends/releases/tag/v0.4.3), on [crates.io](https://crates.io/crates/weirdnet-backends/0.4.3) and [docs.rs](https://docs.rs/weirdnet-backends/0.4.3). See the entry below and [CHANGELOG.md](CHANGELOG.md). Next: Ymir P3a uses it.

## 2026-11-24: node reservations (0.4.3)

What changed (see [CHANGELOG.md](CHANGELOG.md)): Michael approved a "hold this GPU, place nothing here" command for Ymir's training plan (P3a), 2026-11-24. `Supervisor::reserve(holder)` sets the reservation first, so loads waiting on `ops` see it. It then stops every running engine under `ops` (each drains up to `drain_timeout`). `load_with` refuses while reserved (checked before the backoff wait and again under `ops`; `force` too), so loads on demand, swaps and crash restarts start nothing. `ModelHost` refuses requests (with `wait_for_model` too). The same holder again is a no-op; another holder gets `Unavailable`; `release` by another holder gets `BadRequest`. The reservation is in memory only: an application that must keep it across a restart records it and reserves again at start (Ymir does). node/1: `Reserve { holder }`, `Release { holder }`, `NodeClient::reserve`/`release`, `Capability::reserved`, `Health::reserved` (serde default, skipped when none, so records stay the same for unreserved nodes and older readers), and `GroupUp` refused while reserved. `NodeService::watch` pushes a fresh record on every reservation change. There are no new `SupervisorEvent` variants, because older readers of `Health::events` would fail on them. Additive, so a patch release.

Checks run: fmt; clippy `--all-features --all-targets -D warnings`; tests `--all-features` (33 unit, 12 adapter, 2 node); docs with `-D warnings`. New: `a_reservation_stops_every_engine_and_starts_none`, and a reserve section in `node1_round_trip` (record, refused load, infer and group job, another holder, health, release).

Not tested: real engines; a node before 0.4.3 receiving `Reserve` (it can't decode the command, so the call fails).

## 2026-11-24: released 0.4.2

What changed: Released with `scripts/weirdnet_release.py` (approved by Michael, 2026-11-24). Release commit [`ae57b61`](https://github.com/WeirdBrains/weirdnet-backends/commit/ae57b61), tag [`v0.4.2`](https://github.com/WeirdBrains/weirdnet-backends/releases/tag/v0.4.2), on [crates.io](https://crates.io/crates/weirdnet-backends/0.4.2) and [docs.rs](https://docs.rs/weirdnet-backends/0.4.2). See the entry below and [CHANGELOG.md](CHANGELOG.md).

## 2026-11-24: engine port race (0.4.2)

What changed (see [CHANGELOG.md](CHANGELOG.md)): the supervisor tells each engine a port it picked and freed, so another process could bind it first (seen in Ymir's tests under load). Now readiness also checks identity: after `/health`, `GET /v1/models` with the launch's key must answer 2xx and list the launch id (alias, `aliases` or a module); 401/403 or another model list means a stranger holds the port. That try's engine is stopped and the launch goes again on a new port (`PORT_TRIES` = 3). An engine that exits while loading is retried too when its port is held by someone else now or its log since the launch says the address was in use ("couldn't bind", "address already in use", errno 98/48, ...); such a try isn't a crash (no `Crashed` event, no crash count). Engine-agnostic, so no parsing of `--port 0` output (llama-server b12628 can bind port 0 and logs it, vLLM can't report it cleanly). MLX-LM: the advertised port is the proxy's, bound before the engine starts; the engine's private port gets the exit-and-retry path only (MLX-LM has no key to check). Wrapped servers: nothing picked, unchanged. Bug fix, so a patch release.

Checks run: fmt; clippy `--all-features --all-targets -D warnings`; tests `--all-features` (33 unit, 11 adapter, 2 node). New: `a_taken_port_is_retried_on_another` (mock modes: a stranger answering with another key, for llama.cpp and vLLM; "couldn't bind" in the log and exit; another process holding the port), unit tests for the model-list and log checks. The mock engine serves `/v1/models` behind its key.

Not tested: real llama-server and vLLM racing for a port. Checked against llama.cpp b12628 source: `/v1/models` is behind the API key (only `/health` is public) and lists the `--alias` as `id`; vLLM puts `/v1/*` behind `VLLM_API_KEY` and lists `--served-model-name`.

## 2026-11-23: released 0.4.1

What changed: Released with `scripts/weirdnet_release.py` (approved by Michael, 2026-11-23). Release commit [`8681927`](https://github.com/WeirdBrains/weirdnet-backends/commit/8681927f0ef71feb5c953efa3a18a35c9aefedda), tag [`v0.4.1`](https://github.com/WeirdBrains/weirdnet-backends/releases/tag/v0.4.1), on [crates.io](https://crates.io/crates/weirdnet-backends/0.4.1) and [docs.rs](https://docs.rs/weirdnet-backends/0.4.1). See the entry below and [CHANGELOG.md](CHANGELOG.md).

## 2026-11-23: live LoRA adapter changes and per-request scale (0.4.1)

What changed (see [CHANGELOG.md](CHANGELOG.md)): `Supervisor::add_adapter_live`/`remove_adapter_live` (vLLM run-time `/v1/load_lora_adapter` and `/v1/unload_lora_adapter`; vLLM with LoRA on starts with `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`; `ModelLaunch::lora_slots` turns LoRA on with no adapters at start); `set_adapter_scale` (llama.cpp, live); `Request::adapter_scale` per request (weirdnet-agent 0.5.2) and `complete_scaled`; llama.cpp re-adding a file the engine has loaded is live; models/1 `ServeAdapter`, `UnserveAdapter`, `AdapterScale`. Additive, so a patch release.

Checks run: fmt; clippy `-D warnings` default and `--all-features`; tests `--all-features` (32 unit, 10 adapter, 2 node); `cargo doc -D warnings`. The mock engine now serves vLLM's run-time LoRA endpoints and checks `--max-loras`.

Not tested: real llama-server and vLLM. Checked against llama.cpp b12628 server source: llama-server cannot load a new adapter file at run time (`POST /lora-adapters` only rescales those from `--lora`), so a new file on llama.cpp still needs a base restart. vLLM's run-time endpoints follow its docs; not run on a GPU here.

What's left and next: weirdnet-alerts to accept 0.4; Ymir to use the live calls.


## 2026-11-22: weirdnet-model 0.5.2 from crates.io

What changed: `weirdnet-model = "0.5.2"` from crates.io; dropped the development `[patch.crates-io]` that pointed at weirdnet-model's lora-adapters branch. Ready to merge to main and release 0.4.0.

Checks run: after this change, on this checkout: fmt; clippy `-D warnings` with `--all-features` and `--no-default-features`; tests with `--all-features`, default and `--no-default-features`; `cargo doc -D warnings` with `--all-features`.

Not tested: as in the entry below.

What's left and next: merge to main and release 0.4.0 (approved).


## 2026-11-22: LoRA adapters (branch lora-adapters)

What changed (the [lora-adapters](https://github.com/WeirdBrains/weirdnet-backends/tree/lora-adapters) branch, not on main; see [CHANGELOG.md](CHANGELOG.md) `Unreleased`):

- `LoraAdapter` and `ModelLaunch::adapters` (`ModelLaunch` is now `#[non_exhaustive]`), `with_adapters`, `served_ids`, `check_adapters`. llama.cpp: `--lora PATH` per adapter and `--lora-init-without-apply`; each request sets `"lora":[{id,scale}]` (a base with adapters sends `"lora":[]`). vLLM: `--enable-lora`, a single `--lora-modules` list (only the last flag counts in vLLM) and `--max-loras N`; a request names the adapter as `model`.
- `openai::Target`, `chat_body_for`, `completion_body_for`.
- Supervisor: adapters resolve to their base for chat, completion, state and capabilities; `load(adapter)` loads the base (restarting it when the adapter was added while it ran); `unload` and `embed` of an adapter are refused; `remove_model(base)` removes its adapters; `ModelStatus::base` and a row per adapter; `add_adapter` (`AdapterChange::Live`/`NextLoad`) and `remove_adapter`.
- models/1: `Pull::adapter_for`, `RepoFits::adapters`, `StoredEntry` covers adapters; architecture and base-model mismatches are refused.
- `Cargo.toml` takes `weirdnet-model` from git (`[patch.crates-io]`, its lora-adapters branch) for the unreleased adapter API, and `weirdnet-model` is no longer optional. This is why the work stays off main.

Checks run: `cargo fmt --check`; clippy `-D warnings` default, `--all-features` and `--no-default-features`; tests default, `--all-features` (32 unit, 9 adapter, 2 node) and `--no-default-features`; `cargo doc` with `-D warnings`. Engine-free: the mock engine parses `--lora`/`--lora-modules` and answers per adapter and scale; GGUF LoRA headers are written by the tests. `cargo package` was skipped (the git patch).

Not tested: a real llama.cpp or vLLM with adapters (checked against the llama.cpp b12590 server source: the per-request `lora` field, ids not listed get scale 0, an empty list uses the global scales, which `--lora-init-without-apply` sets to 0); a real Hub adapter pull.

What's left and next: once weirdnet-model 0.5.2 is published, set `weirdnet-model = "0.5.2"`, drop `[patch.crates-io]`, `cargo update -p weirdnet-model`, merge to main and release as 0.4.0 (breaking), after m3talsmith approves.

## 2026-11-21: release 0.3.0

What changed: `release: v0.3.0` with `scripts/weirdnet_release.py` (approved by m3talsmith together with [weirdnet-model](https://crates.io/crates/weirdnet-model) 0.5.1 and [weirdnet-alerts](https://crates.io/crates/weirdnet-alerts) 0.2.0, released in that order). Tag `v0.3.0`, published to [crates.io](https://crates.io/crates/weirdnet-backends/0.3.0), docs on [docs.rs](https://docs.rs/weirdnet-backends/0.3.0). Breaking for `node` users: weirdnet-model 0.5.1 is required and 0.4 is no longer accepted.

Checks run: CI green on main (6977f1f) before the release; the release script's checks from `release.toml`.

Not tested: as in the entries below.

What's left and next: weirdnet-site pages for backends 0.3.0; Ymir can move to weirdnet-backends 0.3 with weirdnet-model 0.5.1 and weirdnet-alerts 0.2.

## 2026-11-21: weirdnet-model 0.5.1 from crates.io, merged to main

What changed (merges the [ymir-models](https://github.com/WeirdBrains/weirdnet-backends/tree/ymir-models) branch into main; see [CHANGELOG.md](CHANGELOG.md) `Unreleased`):

- `Cargo.toml` takes [weirdnet-model](https://crates.io/crates/weirdnet-model) `"0.5.1"` from crates.io and drops the `[patch.crates-io]` git patch; `Cargo.lock` follows. The `node` feature no longer takes weirdnet-model 0.4 (breaking, noted in the changelog).
- `models/1` and `Supervisor::add_model` are now on main.

Checks run: `cargo fmt --check`; clippy `-D warnings` default and `--all-features`; tests default, `--all-features` (28 unit, 8 adapter, 2 node) and `--no-default-features`; `cargo doc` with `-D warnings`; `cargo package`.

Not tested: as in the models/1 entry below (real transport, mid-download stream close, gated repos, real engine load after a pull).

What's left and next: release 0.3.0 (approved by m3talsmith together with weirdnet-model 0.5.1 and weirdnet-alerts 0.2.0).

## 2026-11-21: models/1 (branch ymir-models)

What changed (commit 61841af on the [ymir-models](https://github.com/WeirdBrains/weirdnet-backends/tree/ymir-models) branch, not on main; see [CHANGELOG.md](CHANGELOG.md) `Unreleased`):

- `models` (feature `node`): `/weirdnet-backends/models/1`. `ModelsService` admits only what its `Authorize` admits (meant for `RosterAuth`, the owner's devices) and runs nothing for anyone else. `Search`, `Files` (fits against the node's budget, KV from the repo's GGUF header), `Pull` (progress, resume, split GGUFs, the largest that fits when no model is named; `serve`/`load` hand it to the supervisor through `add_model`), `List` and `Remove` (stops serving first). Closing a pull's stream cancels it. `ModelsServer` serves it on a `weirdnet-net` node; `ModelsClient` is the owner's side. The Hugging Face token is the node's own and is never in a message.
- `Cargo.toml` takes `weirdnet-model` from git (`[patch.crates-io]`, weirdnet-model main) because it needs the unreleased Hub, fit, token and split-download API. This is why the work stays off main.

Checks run: `cargo fmt --check`; clippy `-D warnings` default and `--all-features`; tests default, `--all-features` (28 unit, 8 adapter, 2 node) and `--no-default-features`; `cargo doc` with `-D warnings`. The models/1 tests run over a memory dialer against a local mock Hub: a stranger is refused before anything runs; the owner searches, sees fits, pulls the best fit and a two-part split model, serves without a restart, lists and removes. CI runs only on main, so this branch has local checks only. `cargo package` was skipped (the git patch).

Not tested: models/1 over a real `weirdnet-net` transport with `RosterAuth` (memory dialer only); cancelling by closing the stream mid-download (cancellation through the progress callback is tested); a real gated repo or real engine load after a pull.

What's left and next: once weirdnet-model 0.5.1 is published, set `weirdnet-model = "0.5.1"`, drop `[patch.crates-io]`, merge to main and release as 0.3.0 (breaking: drops weirdnet-model 0.4), after m3talsmith approves the versions.

## 2026-11-21: models at run time, weirdnet-model 0.5

What changed (commit cf294da, on main, unreleased; see [CHANGELOG.md](CHANGELOG.md) `Unreleased`):

- `Supervisor::add_model` and `Supervisor::remove_model` change the served models without a restart, with `SupervisorEvent::Added` and `Removed`; `Supervisor::launches` lists the launch settings.
- The `node` feature takes [weirdnet-model](https://crates.io/crates/weirdnet-model) `">=0.4, <0.6"`. Its `hw::Hardware` and `hw::Budget` are the same in 0.4 and 0.5, and an app on 0.5 now gets a single copy (it got two with 0.2.0).

Checks run: `cargo fmt --check`; clippy `-D warnings` default and `--all-features`; tests default, `--all-features` (26 unit, 8 adapter, 2 node) and `--no-default-features`; `cargo doc` with `-D warnings`; `cargo package`. A dependency probe with weirdnet-agent 0.5, weirdnet-model 0.5, weirdnet-mcp 0.5.3 and this crate resolves one weirdnet-agent and one weirdnet-model.

Not tested: a real engine with a model added at run time (the mock engine only); Windows.

What's left and next: a patch release (proposed 0.2.1) once m3talsmith approves it. The `models/1` protocol (search, fit, pull, list, remove for the owner) is on the [ymir-models](https://github.com/WeirdBrains/weirdnet-backends/tree/ymir-models) branch until weirdnet-model 0.5.1 is out.
