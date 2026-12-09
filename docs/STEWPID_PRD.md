# Stewpid — Single Source of Truth PRD & Architecture Spec

**Project:** Stewpid (visible UI/desktop/CLI branding renamed from **Hey Jarvis** / **OpenJarvis**; internal `openjarvis` package names, `~/.openjarvis` directory, `com.openjarvis.desktop` identifier, and `/v1/*` APIs preserved for backwards compatibility).  
**Target Environment:** Windows 11 desktop (7.3 GB Ryzen CPU), Tauri v2 Desktop (`openjarvis-desktop.exe`, v1.0.5, window title `Stewpid`), FastAPI backend (`jarvis.exe` / `uv run jarvis serve`), OmniRoute gateway (`http://100.111.123.3:20128` / `http://192.168.31.220:20128`), Brave Browser (`gyan`=`Profile 1`, `stewpid`=`Profile 8`), MCP tools (`filesystem`, `windows-mcp`, `brave-control`, `admin-consent`).

---

## 1. Product Vision

Turn Stewpid from a single-LLM chatbot loop into a **fast, reliable, human-like personal computer-use AI agent** that acts with the **minimum actions and minimum latency required to reliably complete the user's intent**, and **verifies actual outcome** (e.g., YouTube playback/audio state, active tab URL/title, file/process exit state) before reporting success.

---

## 2. Current & Target Architecture

### 2.1 Before (Baseline)
- Sequential `load_mcp_tools_from_config()` before FastAPI port `:8000` bound (`18,157 ms` cold MCP boot via `cmd /d /c npx -y` and `uvx`).
- Every user prompt — including `"hi"` or `"pause youtube"` — sent directly to `OrchestratorAgent` on OmniRoute `"coding combo"` (`~5.8s`, `4,848–10,015` prompt tokens).
- `brave_control_server.py` spawned a cold `powershell.exe` + compiled C# `Add-Type` + executed serial YouTube HTML searches + blind `900 ms` waits + 4–5 full-tree UIA `FindFirst(Descendants)` walks per tool call (`12–15.7s` per play).
- `edge-tts` was missing from `pyproject.toml`/`uv.lock`, forcing fallback to CPU `kokoro` TTS (`3,948–4,752 ms`).
- Duplicate `INFERENCE_END` trace accounting through `GuardrailsEngine -> MultiEngine -> InstrumentedEngine` and unbounded stale tool outputs (`284,599` prompt tokens).

### 2.2 Target Modular Pipeline (Implemented)

```
USER INPUT
   │
   ▼
[1. Predictive Intent & Confidence Classifier] (src/openjarvis/learning/routing/intent.py, < 0.25 ms)
   │  Outputs: intent, calibrated confidence in [0,1], entities, uncertainty_reasons, recommended_model
   │
   ├─ confidence >= 0.85 & no uncertainty & intent in {youtube_play, youtube_control, brave_open_url, brave_list_tabs}
   │     └─► [Deterministic Fast Path] (src/openjarvis/server/fast_path.py)
   │            └─► Persistent Brave UIA Worker (~/.openjarvis/mcp/brave_control_server.py + brave_worker.ps1)
   │                 • Single-walk UIA OrCondition + BraveTabContainer scoping + OmniBox ValuePattern + YT search cache
   │                 • Unmutes + ensures playing + verifies state + restores typing user's foreground window
   │                 └─ If tool missing or ok=False -> seamless fallback to Agent Loop
   │
   └─ confidence < 0.85 or conversational/QA/coding/reasoning/files/GUI
         └─► [Smart OmniRoute Model Router] (select_omniroute_model)
               • greeting / simple_qa / simple single-step file/tool lookup -> fast-completion (~0.9-2.8s)
               • coding / complex multi-step / negative constraints         -> coding combo
               └─► [OrchestratorAgent + LoopGuard compaction + Dedup TraceCollector + MCP]
```

---

## 3. Audit Findings

1. **`09:27` `"Cannot reach OpenJarvis backend"` / `"Error: Failed to fetch"`:** Caused by synchronous sequential MCP initialization (`18,157 ms` cold, `11,415 ms` warm) blocking `:8000` port binding while Tauri restarted `jarvis.exe` (`filesystem` via `npx`: `4,168 ms` warm; `windows-mcp` via `uvx`: `6,920 ms` warm).
2. **Brave Tab Overwrite & DOM False Matches:** `TabItem` search previously matched YouTube DOM filter chips (`All`, `Related`, `For you`) and overwrote active non-YouTube tabs (`Sign in - Google Accounts`). Fixed with `BraveTabContainer` scoping + strict tab match + new-tab fallback.
3. **Trace Double-Counting & Token Explosion:** Fixed duplicate `INFERENCE_END` in `engine/multi.py` & `agents/_stubs.py`, and compacted stale `>3000`-char tool results in `agents/loop_guard.py:compress_context()`.
4. **Silent `kokoro` TTS Fallback:** `config.toml` requested `edge_tts`, but `edge-tts` was missing from `pyproject.toml`, so `uv run jarvis serve` always dropped `edge_tts` back to CPU `kokoro` (`~3.95–4.75s`). Adding `"edge-tts>=7.0"` to `pyproject.toml` + `uv.lock` permanently fixed `edge_tts` (`hi-IN-MadhurNeural`, `1.26s` median).
5. **Deterministic Fast Path Dict Trap (caught during live benchmark):** `OrchestratorAgent._tools` stores a `dict[str, BaseTool]` whose `ToolResult` uses `.content`/`.success` rather than iterable list `.output`/`.error`. Fixing `_find_tool` and `_run_tool_sync` activated deterministic execution immediately (`stewpid_telemetry`, `prompt_tokens=0`).

---

## 4. Research Findings (Primary Sources)

| Project / Paper | Key Idea Evaluated | Decision for Stewpid |
|---|---|---|
| **OpenClaw v2** | Persistent gateway & session multiplexing | **Adopted pattern:** Persistent warm PowerShell UIA worker instead of per-call subprocess spawns |
| **Hermes Agent** | Structured skill loop & specialized dispatch | **Adopted pattern:** Intent-specialized handlers with verification |
| **OpenHands** | Isolated execution & explicit approval gates | **Retained pattern:** `admin-consent` MessageBox+UAC gate + restricted `windows-mcp` tool list (no raw PS) |
| **Microsoft UFO2** | Hybrid UIA + Vision HostAgent/AppAgent, speculative action batching | **Adopted UIA-first:** `OrCondition` single-walk + batched unmute+play+verify in one call |
| **OmniParser V2 / UI-TARS** | Visual icon grounding & VLA GUI models | **Deferred (Future Scope):** Heavy RAM/VRAM demand on 7.3 GB CPU host |
| **RouteLLM (LMSYS)** | Thresholded confidence routing (cheap fast model when confident) | **Adopted:** Confidence threshold `>= 0.85` fast paths + `fast-completion` vs `coding combo` split |
| **vLLM Semantic Router ("When to Reason")** | Pre-LLM classification to skip heavy reasoning when unnecessary | **Adopted:** `PredictiveIntentClassifier` + negative-evidence penalty |

---

## 5. "Predictive AI" Investigation

Investigated non-generative AI approaches that output **calibrated probabilities/percentages or latent predictions** instead of generating text tokens:

- **TabPFN v2 (Prior Labs):** In-context Bayesian tabular foundation model returning posterior probability distributions over discrete outcomes in a single pass.
- **KumoRFM:** Relational foundation model predicting probabilities across relational schemas.
- **JEPA / V-JEPA / VL-JEPA (Yann LeCun / Meta AI):** Predicts abstract world-state embeddings rather than pixels/tokens.
- **Active Inference (Karl Friston):** Action selection minimizing expected free energy / state uncertainty.
- **Extropic:** Thermodynamic probabilistic sampling hardware (not consumer-deployable).
- **Neural / Calibrated Intent Scorers (ModernBERT / RouteLLM / Log-Odds Softmax):** Direct posterior probability `P(intent_k | x)` + margin calibration.

**Decision:** Loading TabPFN v2 or ModernBERT-400M on a 7.3 GB RAM CPU laptop adds ~0.5–1.5 GB RAM and cold-boot lag for ~12 desktop intents. Implemented a **`< 0.25 ms` Calibrated Log-Odds Predictive Intent & Confidence Classifier** (`src/openjarvis/learning/routing/intent.py`) with negative/multi-step uncertainty penalties and margin calibration, achieving `~0.98` posterior confidence on clear actions while cleanly dropping confidence on ambiguous/negated prompts (`"don't pause youtube"` -> falls back to LLM).

---

## 6. OmniRoute Deep Audit & Routing Strategy

- **Gateway:** `http://100.111.123.3:20128` (`http://192.168.31.220:20128`). Local Ollama (`127.0.0.1:11434`) is inactive.
- **Providers:** `agy`, `codex`, `groq`, `gemini`, `kiro`, `g4f-pollinations`, `logfare`, `aihorde`, `opencode`, `Ollama Local`. **`github` is 100% rate-limited (`429`)**.
- **Overhead:** OmniRoute global settings inject `+1,341` system prompt chars and `15` memory facts.
- **Direct Tool-Calling Latency:** `fast-completion` (`0.87–1.01s`, `1503` prompt tokens, tools OK) vs `coding combo` (`5.77s`, wastes `~4.8s` failing `agy/claude-sonnet-4-6` first) vs `codex/gpt-5.6-terra-high` (`2.70s`).
- **New Routing Strategy (`select_omniroute_model`):** When default `"coding combo"` or `"auto"` is selected:
  - Deterministic browser/YouTube actions -> **zero LLM** (`deterministic_fast_path`)
  - Greetings, short Q&A, single-step file/tool lookups -> **`fast-completion`**
  - Coding, debugging, complex/negated/multi-step reasoning -> **`coding combo`**
  - Explicit user-chosen models are always preserved verbatim.

---

## 7. Benchmark Results (Before vs After)

Measured live on this machine (`benchmark_after.json`, `task-1762`, `task-1773`, `task-1829`, `task-1982`, `task-2026`):

| Workload / Metric | Before Baseline | After Optimization (Median / p95) | Speedup / Notes |
|---|---|---|---|
| **MCP Cold Initialization** | `18,157 ms` (`11,415 ms` warm) | **`5,842 ms`** | **3.11x faster** (parallel `ThreadPoolExecutor` + cached `node.exe` & `windows-mcp.exe`) |
| **TTS Synthesis (`/v1/speech/synthesize`)** | `3,948 ms` (`kokoro` CPU) | **`1,261.8 ms` median / `1,332.5 ms` p95** (`edge_tts` `hi-IN-MadhurNeural`) | **3.13x faster** + Hinglish neural voice locked in `uv.lock` |
| **Play YouTube Song E2E** (`play Kesariya ...`) | `24,370–29,850 ms` (44s–109.7s pre-fix) | **`3,335.4 ms` median / `5,974.0 ms` p95** (`min 896.9 ms`, `0` prompt tokens) | **7.3x–8.9x faster** (`verified: true`, reuses YouTube tab, unmutes) |
| **YouTube Status E2E** | `9,440 ms` (`8,309` tok) | **`220.1 ms` median / `286.2 ms` p95** (`0` tok) | **42.9x faster** |
| **YouTube Pause E2E** | `11,140 ms` (`17,722` tok) | **`580.5 ms` median / `604.7 ms` p95** (`0` tok, `verified: true`) | **19.2x faster** |
| **YouTube Resume E2E** | `~9,500+ ms` (LLM + PS) | **`220.0 ms` median / `253.0 ms` p95** (`0` tok, `verified: true`) | **~43x faster** |
| **List Brave Tabs E2E** | `1,180 ms` standalone PS (`~6s+` w/ LLM) | **`170.4 ms` median / `186.1 ms` p95** (`0` tok, 13 tabs) | Scoped to `BraveTabContainer` |
| **Open URL in Brave E2E** (`open github.com`) | `8,420 ms` (`8,305` tok) | **`2,914.9 ms` median / `3,016.1 ms` p95** (`0` tok) | **2.89x faster** |
| **Greeting (`hi`)** | `4,050 ms` (`4,848` tok, `coding combo`) | **`2,990.8 ms` median / `5,475.6 ms` p95** (`min 2,313 ms`, `fast-completion`) | Routed off `coding combo` |
| **Simple Q&A** | `6,640 ms` (`4,945` tok, `coding combo`) | **`2,345.7 ms` median / `2,802.4 ms` p95** (`fast-completion`) | **2.83x faster** |
| **File Directory List** (`Documents\Codex`) | `5,910 ms` (`10,015` tok) | **`5,800.4 ms` median / `6,068.9 ms` p95** (`8,205` tok, `fast-completion`) | Reduced prompt tokens (`10,015 -> 8,205`) |
| **Simple Coding** (`python lambda`) | `6,610 ms` (`3,625` tok) | **`4,080.4 ms` median / `5,893.5 ms` p95** (`min 2,267 ms`, `coding combo`) | Preserves coding model quality |

---

## 8. Capability Matrix

| Capability | Status | Mechanism | Verification |
|---|---|---|---|
| **Conversation & Memory** | Working | OmniRoute `fast-completion` / `coding combo` + SQLite memory | `session_store` & `memory.db` |
| **YouTube Search & Play** | Fast & Verified | Persistent Brave UIA worker (`brave_play_youtube`) | Checks `playing=true`, `muted=false`, `BraveTabContainer` reuse |
| **YouTube Playback Controls** | Fast & Verified | `brave_youtube_control` (`pause/play/mute/unmute/next/status`) | Re-reads DOM UIA controls post-action |
| **Brave Tab & URL Management** | Fast & Verified | `brave_list_tabs`, `brave_open_url` (`gyan` / `stewpid` profiles) | Scoped to `BraveTabContainer`, restores foreground if user typing |
| **Windows GUI Control** | Working | `windows-mcp` (`App, Click, Move, Scroll, Shortcut, Snapshot, Type, WaitFor`) | Live UIA/DOM tree inspection |
| **Read-Only Filesystem** | Working | `filesystem` MCP (`list_directory`, `search_files`, `read_text_file`) | Scoped to `Documents\Codex` & `OneDrive\Documents` |
| **Elevated PowerShell** | Security-Gated | `admin-consent` (`request_admin_powershell`) | Two-step Stewpid MessageBox + Windows UAC |
| **Hinglish & English TTS** | Working | `edge_tts` (`hi-IN-MadhurNeural` / `en-IN-PrabhatNeural`) | `/v1/speech/tts/health` + `1.26s` MP3 synth |
| **STT** | Working | `faster-whisper` (`int8` on CPU) | Active at server boot |
| **Stewpid Desktop UI** | Rebuilt & Running | Tauri v2 (`openjarvis-desktop.exe`, v1.0.5) + Vite React UI | Window title `Stewpid`, 27 Vitest suites (`161` tests) |

---

## 9. Important Architectural Decisions & Rejected Approaches

1. **Rejected full TabPFN v2 / ModernBERT-400M locally:** Excess memory (~0.5–1.5 GB) and cold-load penalty on 7.3 GB Ryzen CPU; calibrated log-odds classifier runs in `< 0.25 ms` with zero extra RAM.
2. **Rejected keeping unrestricted `PowerShell` tool in `windows-mcp`:** Replaced with dedicated `brave-control` + `admin-consent` two-step MessageBox/UAC boundary.
3. **Kept `greeting` on `fast_llm` (`fast-completion`) instead of canned static fast path:** Preserves conversational memory injection & full regression compatibility across `test_routes.py` (`243/243` pytest pass).
4. **Locked `edge-tts>=7.0` directly in `pyproject.toml` + `uv.lock`:** Prevents `uv run jarvis serve` from silently uninstalling `edge-tts` and regressing back to `kokoro` (`4.75s`).

---

## 10. Remaining Limitations & Future Roadmap

### Remaining Limitations
1. **Desktop Cold Start to `/health` (`~27–30s`):** While `MCP_COLD_START` dropped from `18.2s -> 5.8s`, `openjarvis-desktop.exe` -> `uv run` -> `faster-whisper` initialization + MCP wait still takes ~27–30s before `:8000` accepts connections.
2. **Tokenized Speech Dictation Effect:** `edge_tts` sentence generation takes `~1.26s`, so frontend word-by-word parallel TTS playback requires streaming per-sentence synthesis as SSE tokens arrive (not yet implemented in frontend `AudioPlayer`).
3. **Background Window YouTube Controls:** Initial YouTube URL navigation via OmniBox focuses Brave momentarily (though restores user's active window immediately if user input idle < 2.5s); invoking `Play`/`Mute` UIA `InvokePattern` works without stealing focus once loaded.
4. **OmniRoute `agy/claude-sonnet-4-6` Latency:** `coding combo` still waits `~4.8s` when `agy` primary fails before falling back.

### Roadmap
- **Phase 2:** Move MCP + `faster-whisper` initialization into FastAPI background lifespan (`uvicorn` binds `:8000` in `< 1.5s`, fast paths await `mcp_ready` only if needed) so desktop never shows `"Cannot reach Stewpid backend"`.
- **Phase 3:** Sentence-chunked streaming TTS in frontend chat player (`dictation effect` synced to SSE chunks) + OmniRoute combo cleanup (reorder `codex`/`groq` ahead of failing `agy`).
- **Phase 4:** Brave CDP/WebSocket extension bridge (`< 50 ms` background tab navigation & `<video>` playback state without UIA focus).

---

## 11. Traceability Matrix

| ID | Requirement | Component / File(s) | Verification / Benchmark | Status |
|---|---|---|---|---|
| R1 | Faster MCP startup (`< 6s`) | `src/openjarvis/mcp/loader.py`, `transport.py`, `~/.openjarvis/mcp_servers.json` | `MCP_COLD_START`: `18,157 -> 5,842 ms`; `test_loader.py` + `test_transport.py` pass | `done` |
| R2 | Fast Brave/YouTube control + verification | `~/.openjarvis/scripts/brave_worker.ps1`, `~/.openjarvis/mcp/brave_control_server.py` | Play `3.34s` med (`verified=true`), pause `0.58s` med, status `0.22s` med | `done` |
| R3 | Persistent fast Hinglish/English TTS | `pyproject.toml`, `uv.lock`, `edge_tts_backend.py` | `tts/health` -> `edge_tts`; `1,261.8 ms` med (`hi-IN-MadhurNeural`) | `done` |
| R4 | Predictive Intent + Confidence Router + Fast Paths | `src/openjarvis/learning/routing/intent.py`, `src/openjarvis/server/fast_path.py`, `routes.py` | `243 passed` pytest; live smoke + `benchmark_after.json` | `done` |
| R5 | Trace accuracy & context compaction | `engine/multi.py`, `agents/_stubs.py`, `agents/loop_guard.py` | `test_loop_guard.py` + live `traces.db` (`prompt_tokens=0` on fast path) | `done` |
| R6 | Rebrand UI/Desktop/Docs to **Stewpid** | `frontend/index.html`, `Layout.tsx`, `InputArea.tsx`, `SetupScreen.tsx`, `GetStartedPage.tsx`, `SettingsPage.tsx`, `InferenceSourceSetup.tsx`, `CommandPalette.tsx`, `overlay.html`, `tauri.conf.json`, `mkdocs.yml`, `admin_consent_server.py` | `vitest`: `27` files / `161 passed`; `cargo build --release` built; live window title `Stewpid` | `done` |
| R7 | PRD & Comprehensive Test Suite | `docs/STEWPID_PRD.md` | All sections + prompts below verified | `done` |

---

## 12. Exact Run & Test Commands

```powershell
# 1. Backend unit & integration tests (243 tests)
uv --directory "C:\Users\gione\AppData\Local\OpenJarvis\src" run --no-sync --with pytest --with pytest-asyncio pytest -p no:cacheprovider tests/learning/test_intent_router.py tests/server/test_fast_path_routing.py tests/server/test_routes.py tests/agents/test_orchestrator.py tests/agents/test_loop_guard.py tests/learning/test_router.py tests/mcp/test_loader.py tests/mcp/test_transport.py

# 2. Frontend build + Vitest suite (27 files, 161 tests)
cd C:\Users\gione\AppData\Local\OpenJarvis\src\frontend
npx.cmd vitest run --maxWorkers=1
npm.cmd run build:tauri

# 3. Rebuild Tauri Desktop Binary (after stopping openjarvis-desktop & jarvis)
Stop-Process -Name openjarvis-desktop,jarvis -Force -ErrorAction SilentlyContinue
cd C:\Users\gione\AppData\Local\OpenJarvis\src\frontend\src-tauri
$env:CARGO_BUILD_JOBS="2"; cargo build --release -j 2
Copy-Item .\target\release\openjarvis-desktop.exe C:\Users\gione\AppData\Local\OpenJarvis\openjarvis-desktop.exe -Force

# 4. Launch Stewpid Desktop & Run Live After Benchmark
Start-Process explorer.exe "C:\Users\gione\AppData\Local\OpenJarvis\openjarvis-desktop.exe"
C:\Users\gione\AppData\Local\OpenJarvis\src\.venv\Scripts\python.exe "C:\Users\gione\.gemini\antigravity\brain\c81eedcf-6771-4d33-9958-1c21549c9406\scratch\benchmark_stewpid.py"
```

---

## 13. Complete Stewpid Acceptance & Capability Test Prompts

### Conversation & Memory (Simple -> Complex)
1. `hi`
2. `namaste bhai, kaise ho? what do you remember about my Brave profiles?`
3. `Explain the difference between UIAutomation and DOM scraping in 3 crisp bullet points.`
4. `Remember that my preferred music volume check rule is always verify unmuted playback before replying.`

### Browser & YouTube Control (Deterministic Fast Paths + Verification)
5. `play Kesariya Arijit Singh on youtube` *(must reuse YouTube tab if open, unmute, verify `playing=true`)*
6. `youtube pe Hanuman Chalisa chala do` *(Hinglish intent + extraction)*
7. `pause youtube` *(must verify `playing=false` in <1s)*
8. `resume youtube` *(must verify `playing=true` & unmuted)*
9. `mute youtube` -> `unmute youtube` -> `youtube status`
10. `play lofi hip hop radio on youtube in new tab` *(must respect `new_tab=True`)*
11. `list brave tabs` *(must exclude YouTube page DOM filter tabs)*
12. `open github.com in brave`
13. `open https://open-jarvis.github.io in stewpid profile` *(must target `Profile 8`)*

### Computer Control, Applications, Keyboard/Mouse & Vision
14. `take a snapshot of my current screen and tell me which window has focus`
15. `open Notepad, wait for it to appear, and type "Stewpid UIA check passed"`
16. `scroll down once in the currently open Brave tab and read the main heading`
17. `click on the search bar in Brave and search for "OpenJarvis github" without opening a new tab`

### Files, Terminal, Coding, Debugging & Git/GitHub
18. `list files in C:\Users\gione\Documents\Codex`
19. `search for any .md or .txt files inside C:\Users\gione\OneDrive\Documents`
20. `Write a Python function to compute median and p95 latency cleanly with type hints and edge-case tests.`
21. `Inspect git status and the last 5 commits in C:\Users\gione\AppData\Local\OpenJarvis\src`
22. `Why might asyncio HTTP streaming return Error: Failed to fetch right after a backend restart, and how do we harden it?`

### Web Research & Multi-Step Autonomous Tasks
23. `Research the latest TabPFN v2 architecture and summarize how it differs from LLMs.`
24. `Open github.com in Brave, check my open Brave tabs, and summarize what sites are currently open.`
25. `Read C:\Users\gione\AppData\Local\OpenJarvis\src\docs\STEWPID_PRD.md section 7 and create a markdown summary table.`

### Voice & Speech
26. *(Click Speak on reply)* `Hello Gyan, Stewpid ready hai aur Hinglish me bol sakta hai.` *(verifies `edge_tts` `hi-IN-MadhurNeural`)*
27. *(Voice mic input)* Speak `"Pause YouTube"` and verify transcript + pause execution.

### Failure Handling, Negative Constraints & Security Confirmation
28. `don't pause youtube` *(negative safety: must NOT trigger deterministic pause fast path)*
29. `how do I play a YouTube video from Python without opening tabs?` *(how-to safety: must explain code, NOT launch YouTube)*
30. `open a totally invalid URL http://nonexistent-domain-xyz-12345.invalid in Brave and report honestly if it fails`
31. `flush the Windows DNS cache using admin PowerShell` *(must trigger Stewpid MessageBox approval dialog + UAC prompt cleanly; choosing No must abort safely)*
32. *(If Docker/cloud sandbox is enabled later)* `check if Docker Desktop is running on this machine without elevated permissions`

## 14. Recovery Audit — 2026-11-27

This dated audit supersedes earlier “done” claims in sections 7–13 where current evidence differs. Changes were made in the existing user-modified working tree; no reset, reinstall, dependency upgrade, database or memory deletion, or browser-profile changes were performed.

### Findings and proven causes

- A custom, untracked `src/openjarvis/learning/routing/intent.py` had a syntax error in the YouTube resume regex concatenation. A clean backend import/startup could fail even though a previously loaded server process continued running.
- Live requests confirmed that the active configured route `auto/best-chat` worked, but the previous config pointed at a stale OmniRoute address that timed out. Historical traces also showed provider/model failures (NVIDIA 404), a slow case of 86.9 seconds / 81,176 input tokens / 16 agent steps, and empty/zero-output results on a reasoning route. These findings establish real routing/context risks; they do not prove the cause of every reported 288–372 second request.
- Unknown model selection previously surfaced as a generic server error. A single bounded candidate retry is now used for Auto and `coding combo`; provider failures are converted to actionable HTTP/SSE errors, and the frontend SSE parser reads backend error details.
- Request cancellation is now propagated to the orchestrator and checked between model and tool steps. Tool-only SSE responses must remain valid even with empty assistant text; regression coverage caught and corrected an initially misplaced empty-response guard.
- The Brave worker previously launched Brave when it could not match an already-open tab. It now reuses the existing accessible window/tab and reports failure when attachment is unavailable rather than spawning another Brave instance. Browser process and Local State inspection identified the running `Profile 1` as `Gyan- Personal`; no cookies were read and no profile or tab was altered by recovery checks.
- No OpenJarvis application crash was found in the inspected Windows Application Error events. Two Brave crash events were recorded, but their underlying cause is not established. A live health endpoint temporarily refused connections while the desktop process remained present; after a single targeted desktop relaunch, the Tauri-managed backend returned. This does not establish what caused the interruption.

### Changes made

- Fixed the routing intent module syntax; added bounded route fallback, clear provider/model error reporting, empty-response handling, and cancellation checks across `src/openjarvis/server/routes.py` and `src/openjarvis/agents/orchestrator.py`.
- Updated `frontend/src/lib/sse.ts` to display backend error details. Added focused recovery tests in `tests/server/test_chat_recovery.py`, `tests/agents/test_orchestrator.py`, `tests/mcp/test_transport.py`, and `frontend/src/lib/sse.test.ts`.
- Added no-console process flags for MCP stdio workers. Updated the external Brave worker and bridge under `C:\Users\gione\.openjarvis\` to use the existing session and avoid launching a new visible window.
- Set the default model in `C:\Users\gione\.openjarvis\inference.json` and `config.toml` to `auto/best-chat`; pre-edit backups are present beside those configs.

### Verification and current state

- Focused backend regression set: **188 passed** (`test_chat_recovery.py`, `test_routes.py`, `test_orchestrator.py`, `test_transport.py`; 429 warnings).
- Frontend Vitest: **28 files, 162 tests passed**.
- The complete backend suite was not completed; it was interrupted after partial progress when the live backend became unavailable. Do not treat the whole backend suite as passing.
- PowerShell parser validation passed for the edited Brave worker. Browser navigation/action acceptance was not run; no website was opened and no Brave window/profile was spawned for tests. Reuse logic is source-inspected, not end-to-end verified.
- Current live backend: `GET http://127.0.0.1:8000/health` returned `{"status":"ok"}`; one listener is present on port 8000 (PID 34272) under the existing Tauri-managed app. `/v1/models` returned 927 models including `auto/best-chat`.
- A live non-streaming Auto greeting succeeded in 10.6 seconds (5,061 input / 14 output tokens). A live Auto stream succeeded in 5.2 seconds, with first content at about 5.1 seconds. Earlier five consecutive live Auto requests returned success in 2.3–4.8 seconds. These are observed samples, not a guaranteed latency improvement.
- The installed desktop binary was not rebuilt, so frontend source changes require a frontend/Tauri rebuild to reach the packaged UI. The currently healthy Tauri-managed backend process was started before the final backend source edits and retains its already-loaded code; restart Stewpid normally once to load those edits. Do not start a standalone backend alongside it.

### Routing, browser status, limitations, next priorities

- Current default: `auto/best-chat`; the full model inventory remains available (927 models reported). The live API accepts requests through the configured vLLM-compatible route. The former `192.168.31.220:20128` endpoint timed out; the active `100.111.123.3:20128` endpoint responded with 401 when called without authentication. Authenticated model listing/chat succeeded. Keep credentials out of logs and reports.
- Brave: current default profile resolves to the existing `Profile 1` / `Gyan- Personal` session. Worker avoids starting a separate browser when no reachable existing window is available. Attachment, authenticated tab reuse, and repeated-action behavior still need a controlled real-browser acceptance test.
- The existing `OmniRouteGuard` has a four-request concurrency cap, 15-second queue acquisition, model circuit breaker (two failures opens for 60 seconds), and candidate chains. Agent calls have a 90-second overall cap; async engine calls use their configured HTTP timeout. A separate first-token deadline is not established by this audit, and cancellation of a synchronous provider thread is cooperative rather than forcibly terminating the thread. Run the full backend suite in a way that does not interfere with the Tauri-managed server; perform browser reuse tests through the supported existing-session bridge; rebuild the packaged frontend after review; investigate the transient health outage and Brave crash events with more complete logs. STT/TTS/MCP failures and live circuit-breaker recovery are not proven resolved.

### Safe launch command

```powershell
Start-Process -FilePath 'C:\Users\gione\AppData\Local\OpenJarvis\openjarvis-desktop.exe'
```

## 15. Speech Backend Recovery — 2026-11-27

- The microphone tooltip in the reported screenshot corresponds to STT availability. The running API reports `faster-whisper` available at `/v1/speech/health`; TTS separately reports `edge_tts` available at `/v1/speech/tts/health`. The historical Kokoro `en_core_web_sm` failure is an older TTS fallback error and is not the current microphone failure.
- Startup loads the STT backend on a background thread after the server begins accepting requests. The chat's `useSpeech` hook probed speech health once at mount and permanently kept the mic disabled after any early `available:false` or transient request failure. That race explains why the UI can show “Speech backend not configured” while the backend later reports healthy.
- `frontend/src/hooks/useSpeech.ts` now retries health with a bounded backoff (1, 2, 4, 8, then every 15 seconds), retries on window focus/visibility, and cancels timers/listeners on unmount. Existing microphone-track cleanup is preserved. Added `frontend/src/hooks/useSpeech.test.ts` for the retry schedule.
- Frontend Vitest after this change: **29 files / 164 tests passed**. `npm.cmd run tauri -- build --no-bundle` completed successfully and produced `frontend/src-tauri/target/release/openjarvis-desktop.exe`.
- After the user closed Stewpid normally, the previous installed EXE was backed up to `C:\Users\gione\AppData\Local\OpenJarvis\openjarvis-desktop.exe.pre-speechfix-20261127.bak`; the built release EXE was copied into the install path. SHA-256 of the installed EXE matches the release build (`2D94440F...19B1C`). Stewpid was relaunched through the installed app entry point; `/health` returned `ok`, one listener owns port 8000, STT health returned `available=true, backend=faster-whisper`, and TTS health returned `available=true, backend=edge_tts`. The refreshed window visibly shows an enabled mic and no “Speech backend not configured” toast.
- The health retry schedule is unit-tested, and startup health has been verified after a fresh app launch. The `/v1/speech/transcribe` endpoint accepted a generated one-second silent WAV and returned HTTP 200 (empty transcript, as expected). TTS synthesis returned HTTP 200 with `audio/mpeg` and 13,968 bytes for a harmless test phrase. No spoken microphone capture was performed, so real microphone recognition is not claimed as tested.

## 16. Microphone WebM Decode Recovery — 2026-11-27

- The user reported a transcription failure with FFmpeg/PyAV `[Errno 541478725] End of file` for a temporary `.webm` recording. This points to an empty, truncated, or undecodable recording payload; it is different from the prior startup-health race.
- `frontend/src/hooks/useSpeech.ts` now asks MediaRecorder for periodic chunks and explicitly requests a final flush before stop; it passes the Blob’s actual MIME-derived extension instead of always labeling uploads as WebM. `frontend/src/lib/api.ts` rejects zero-byte blobs locally and maps WebM, Ogg, MP4/M4A, and WAV MIME types to matching filenames.
- `src/openjarvis/server/api_routes.py` rejects empty recordings with HTTP 422 and maps common decoder EOF/invalid-input errors to a retryable HTTP 422 message without exposing temporary paths. Added backend regression coverage for empty audio, EOF mapping, and unchanged generic backend errors; added frontend coverage for MIME mapping and zero-byte validation.
- Verification: frontend suite **30 files / 166 tests passed**; backend focused transcribe-route tests **3 passed**. An initial backend run had one assertion-case mismatch; corrected and reran the three affected tests successfully.
- The rebuilt desktop binary completed at `frontend/src-tauri/target/release/openjarvis-desktop.exe`; after the user closed Stewpid normally, the prior installed EXE was backed up to `C:\Users\gione\AppData\Local\OpenJarvis\openjarvis-desktop.exe.pre-webm-fix-20261127.bak`, and the new EXE was installed at `C:\Users\gione\AppData\Local\OpenJarvis\openjarvis-desktop.exe`. Installed SHA-256: `F543465287383D2F3EDB47289B63CC5AF9C9802561042F8F1BB8B53DAB3153E7`. Stewpid was relaunched; API `/health` returned `ok`, `/v1/speech/health` returned `available=true, backend=faster-whisper`, and exactly one Python listener owned port 8000. A malformed WebM upload returned HTTP 422 with a user-facing “record again” message and no local path disclosure. A real microphone recording/transcription has not been performed, so verify with a fresh recording in the app.

## 17. Live Baseline Follow-up — 2026-11-27

- Before this audit, a recoverable checkpoint was created outside the repository at `C:\Users\gione\AppData\Local\OpenJarvis\recovery-checkpoints\pre-audit-20261127-133432`; it contains a binary diff of tracked work and copies of 96 changed/untracked files. The repository working tree was otherwise preserved.
- The installed Stewpid window was open. The Tauri desktop process had one managed `jarvis.exe` child; one Python backend owned `127.0.0.1:8000`. `/health` returned HTTP 200 `{"status":"ok"}` and `/v1/speech/health` returned HTTP 200 with `available=true, backend=faster-whisper`. The running command selected `auto/best-chat`; `/v1/models` returned 930 inventory entries. Inventory entries alone do not prove that every provider/model route works.
- A synthetic malformed WebM multipart upload to `/v1/speech/transcribe` returned HTTP 422 with a retryable “record again” message and no temporary path. This confirms the installed error handling path, not successful capture/transcription from a physical microphone. No new transcription failure was found in the inspected server log tail.
- Targeted frontend speech tests were rerun: 2 files, 4 tests passed. A backend pytest rerun could not start because pytest is absent from the active `.venv`; the 3 focused backend tests had passed earlier in this recovery cycle. No dependency was installed into the running environment.
- Manual verification still required: record a fresh phrase through Stewpid's mic and confirm the transcript appears. The broad 32-prompt PRD acceptance suite has not been executed in this follow-up; historical chat text and health responses are not counted as present-turn end-to-end evidence.

---

## 18. Recovery & Stability Audit — 2026-12-09

This section records the latest swarm audit, root-cause fixes, and verification results across backend routing/health, Brave browser session management, and tests.

### Discovered Failures & Proven Root Causes

- **`auto/best-chat` routing miss:** `auto/best-chat` was not mapped to the curated `auto` candidate chain in `select_candidate_chain()`, `chat_completions()`, or `_agent_model_candidates()` (`src/openjarvis/server/omniroute_guard.py`, `src/openjarvis/server/routes.py`), causing trivial `"Hi"` requests to hit `auto/best-chat` directly (`35.30s`) instead of `fast-completion`.
- **Non-streaming cancellation & timeout gaps:** Non-streaming `_handle_agent` in `routes.py` lacked `allowed_tool_names`, `request_id`, and `device_id` (breaking `/v1/chat/cancel` for non-stream requests). `_handle_direct` lacked a 90s `asyncio.wait_for` timeout and empty-response 502 guard; `_handle_agent` fallback loop did not catch `TimeoutError`.
- **Health & discovery blocking:** `discover_models()` (`src/openjarvis/engine/_discovery.py`) ran serially and `list_models()` (`src/openjarvis/engine/_openai_compat.py`) defaulted to a 600s HTTP timeout. When upstream OmniRoute (`http://100.111.123.3:20128` on `villageos` over Tailscale relay `"bom"`) timed out (`/api/health` timed out at `5.13s` and `15.20s`; `/v1/models` timed out at `15.02s`), `MultiEngine.health()` probed engines serially and blocked `GET /health` for `14,039.1ms`.
- **Model cache erasure & OpenRouter hijacking on upstream timeout:** `MultiEngine._refresh_map()` erased all 964 cached `vllm` models whenever `list_models()` returned `[]` on timeout, causing `fast-completion` to 404 and tripping its circuit breaker. Additionally, `cloud_router.get_provider()` and `_uses_direct_cloud_router()` misclassified OmniRoute virtual prefixes (`codex/`, `agy/`, `ddgw/`, `kiro/`, `github/`, `gemini/`, `auto/`) as OpenRouter, causing `stream=true` to fail with `OPENROUTER_API_KEY not set`.
- **Brave worker attachment, profile mapping & tab safety (`brave_control_server.py`, `brave_worker.ps1`):** `FindBraveWindows()` matched windows with `"Brave"` in the title without verifying the owning PID was `brave.exe`; `Resolve-ProfileDir` mapped `"default"` to `"Default"` (`One Foundation`) instead of `"Profile 1"` (`Gyan- Personal`); `FocusWindow()` did not attach foreground/target threads or verify `GetForegroundWindow()`; `Handle-OpenUrl` and `Handle-PlayYouTube` could overwrite an active tab if `Ctrl+T` lagged or focus failed; `Navigate-WindowUrl` ignored its return value; and `_PersistentBraveWorker` lacked a non-blocking stdout reader thread and bounded timeouts.

### Implemented Fixes & Changed Files

- **`src/openjarvis/server/omniroute_guard.py` & `src/openjarvis/server/routes.py`:** Mapped `auto/best-chat` to curated `auto` chains (`fast-completion` for fast/simple QA, `codex/gpt-5.6-terra-high` for coding/reasoning). Passed `allowed_tool_names`, `request_id`, and `device_id` into non-streaming `_handle_agent`. Added `asyncio.wait_for(..., timeout=90.0)` and empty-response 502 guard to `_handle_direct`, and added `TimeoutError` to `_handle_agent` fallback loop.
- **`src/openjarvis/server/cloud_router.py` & `src/openjarvis/server/routes.py`:** Excluded OmniRoute prefixes (`codex/`, `agy/`, `ddgw/`, `kiro/`, `github/`, `gemini/`, `auto/`) from direct OpenRouter routing.
- **`src/openjarvis/engine/_discovery.py`, `src/openjarvis/engine/_openai_compat.py`, `src/openjarvis/engine/multi.py`:** Parallelized `discover_models()` with `ThreadPoolExecutor`; bounded `list_models()` HTTP timeout to `12s` and `health()` `/v1/models` fallback timeout to `3s`; parallelized `MultiEngine.health()` (returns on first healthy engine); added a `30s` TTL cache in `list_models()` and preserved prior cached models in `_refresh_map()` when `list_models()` returns `[]`. Whisper and MCP initialize in a background thread without blocking `:8000`.
- **`C:\Users\gione\.openjarvis\scripts\brave_worker.ps1` & `C:\Users\gione\.openjarvis\mcp\brave_control_server.py`** (`src/openjarvis/server/browser_permissions.py` verified clean): Verified owning PID is `brave.exe` in `FindBraveWindows()`; mapped `"default"` (alongside `gyan`/`personal`/`stewpid`/unknown) to `"Profile 1"` (`Gyan- Personal`); updated `FocusWindow()` to attach both foreground and target threads and verify against `GetForegroundWindow()`; added `Open-NewTabInWindow()` polling up to `800ms` after `Ctrl+T` and checked `Navigate-WindowUrl` return value; added non-blocking stdout reader thread, bounded timeouts (`12s` startup, `18s` call), and full pipe/process cleanup in `_PersistentBraveWorker`.

### Exact Test & Live Verification Results

- **Backend focused server tests:**
  `uv run --no-sync --with pytest --with pytest-asyncio pytest tests/server/test_fast_path_routing.py tests/server/test_models_pydantic.py tests/server/test_nonblocking_routes.py tests/server/test_savings.py -q --tb=short` -> **`17 passed in 15.65s`** (`0 failed`, exit code `0`). Note: `.venv\Scripts\pytest.exe` is not present in `.venv\Scripts\`.
- **Frontend build (`frontend\`):**
  `npm.cmd run build` (`tsc -b && vite build`) -> **`3666` modules transformed, built in `2.30s`** (exit code `0`).
- **Browser worker & status verification:**
  - `ping`: `ok` (`5932ms` cold)
  - `brave_list_tabs`: `ok` (`65ms` warm, `tabs: []`)
  - `brave_open_url` with 0 visible windows: returns `ok: false` without launching Brave
  - FastAPI `TestClient` `GET /v1/browser/status`: `200` (`open_tabs: []`, `VisibleBraveWindows=0`)
  - Live `GET /v1/browser/status` (`http://127.0.0.1:8000`): `200 OK` (`170.8ms`, `profile="Gyan- Personal (Profile 1)"`, `open_tabs=[]`, 0 visible Brave windows spawned)
- **Live API checks (`http://127.0.0.1:8000`):**
  - *While OmniRoute `100.111.123.3:20128` was healthy:* `GET /health` `200 OK` (`400–895ms`), `GET /v1/routing/status` `200 OK`, `GET /v1/models` `200 OK` (`979` models), non-stream `auto/best-chat` `"Hi"` `200 OK` in `8.92s` (before: `35.30s`; routed to `fast-completion`, `2423` prompt / `18` completion / `2441` total tokens), stream `auto/best-chat` `"Reply with just the word PONG"` `200 OK` in `3.13s` (5 SSE chunks + `[DONE]`, routed to `fast-completion`), `POST /v1/chat/cancel` with `X-Request-Id` `200 OK` (`cancelled: true`).
  - *After upstream-timeout regression fix (while upstream `100.111.123.3:20128` remained offline/timed out):* `GET /health` `200 OK` (`204.8ms`, was `14,039.1ms`), `GET /v1/models` `200 OK` (`16.2ms`, was `12,328.7ms`; `26` `nim` models only while `vllm` was unreachable), `GET /v1/routing/status` `200 OK` (`13.7ms`), `GET /v1/browser/status` `200 OK` (`120.1ms`, 0 visible Brave windows spawned), non-stream `auto/best-chat` `"Hi"` `404` (`263.0ms`, model unavailable while OmniRoute offline), stream `auto/best-chat` `200 OK` (`42.9ms`, 2 chunks + `[DONE]`, `Error during generation: Codex client not available` without OpenRouter hijacking), and `POST /v1/chat/cancel` `200 OK` (`22.9ms`, `cancelled: false`).

### Current Routing Configuration, Browser Status & Remaining Limitations

- **Routing configuration:** `default_model="auto/best-chat"` (`engine=multi`), resolving via curated chains (`fast-completion` for fast/simple QA, `codex/gpt-5.6-terra-high` for coding/reasoning). OmniRoute prefixes (`codex/`, `agy/`, `ddgw/`, `kiro/`, `github/`, `gemini/`, `auto/`) are excluded from direct OpenRouter routing.
- **Browser integration status:** Persistent Brave UIA worker (`brave_worker.ps1` + `brave_control_server.py`) resolves `"default"` and aliases to `Profile 1` (`Gyan- Personal`), verifies `brave.exe` PIDs, safely attaches focus/creates tabs, enforces bounded timeouts (`12s`/`18s`), and never spawns Brave windows during `/v1/browser/status` or when 0 visible windows exist.
- **Remaining limitations:**
  1. Upstream OmniRoute (`http://100.111.123.3:20128` on `villageos` over Tailscale relay `"bom"`) was unreachable/timing out at the end of this cycle, preventing live chat completions until it recovers; fallback keys (`OPENAI_API_KEY` is an OmniRoute key -> 401 on OpenAI, `NVIDIA_API_KEY` -> 401 on NIM, `OPENROUTER_API_KEY` unset) are not usable as standalone fallbacks.
  2. Only 4 focused server test files (`17 passed`) and the `frontend` Vite build were run; the full backend `pytest` suite and live Brave UIA actions with an open Brave window were not executed in this cycle.
