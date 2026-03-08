# 🩺 LangGraph Health AI Agent

A production-grade multi-user agentic health assistant built with **LangGraph** — supporting **Gemini + Ollama** for ultimate flexibility. 

### Key Features
- **⚡ Multi-metric fast paths** — queries like "Show me my resting HR and HRV" execute **without LLM** (~150ms)
- **🔄 Gemini-first, Ollama-fallback** — use cloud (fast) or local (free) gracefully
- **👥 Multi-user support** — patient switching, user context persistence
- **🚀 ~450x faster** for metric queries (80s → 150ms via fast-path)
- **💰 Zero-cost option** — run fully local with Ollama, no API keys needed

---

## 💰 Cost Flexibility

| Component | Fast Option | Free Option | Cost |
|---|---|---|---|
| LLM (planner + responder) | Gemini 2.0 Flash | Ollama (local) | **$0–$0.10/M tokens** |
| Web search | Google Search | DuckDuckGo | **$0 forever** |
| User data search | In-memory chunked keyword search | Same | **$0 forever** |
| Calculations | Safe AST eval + health presets | Same | **$0 forever** |
| UI | Streamlit (open source) | Same | **$0 forever** |
| Hosting (dev) | Localhost | Localhost | **$0 forever** |

**Pick your setup:**
1. **Fast & integrated** → Gemini API + Ollama fallback (requires API key, <$0.10/month on free tier)
2. **Free & local** → Ollama only, no API keys, slower first inference
3. **Hybrid** → Gemini for complex reasoning, Ollama for simple queries

---

## Architecture

```
User Input
    │
    ▼
┌─────────────┐      ┌─────────────┐      ┌─────────────┐
│   PROCESS   │─────▶│   ACTION    │─────▶│   SUCCESS   │
│  (Planner)  │      │ (Executor)  │      │ (Responder) │
│ Ollama LLM  │      │ tool loop   │      │ Ollama LLM  │
└─────────────┘      └──────┬──────┘      └─────────────┘
                            │ loops if tasks remain
                     ┌──────▼──────┐
                     │    FAIL     │
                     └─────────────┘
```

### State Machine

```
PROCESS → ACTION → SUCCESS (terminal)
                 → FAIL    (terminal)
ACTION  → ACTION (loop — pending tasks remain, max 8)
```

---

## Quick Start

### Option A: Gemini + Ollama (Recommended) — 3 min setup
```bash
# 1. Get Gemini API key (free tier: 15 requests/min)
#    → https://aistudio.google.com/apikey

# 2. Install Ollama (one-time, for fallback & local reasoning)
#    → https://ollama.com/download
ollama serve                  # starts server at localhost:11434

# 3. Clone project & install
cd langgraph_healthcare_bot
pip install -r requirements.txt

# 4. Configure
cp .env.example .env
# Edit .env:
#   USE_GEMINI_API=true
#   GEMINI_API_KEY=<your-key>
#   OLLAMA_BASE_URL=http://localhost:11434

# 5a. Streamlit UI (recommended)
streamlit run app.py          # opens http://localhost:8501

# 5b. CLI for quick testing
python3 main.py -q "What's my resting heart rate and HRV?"
```

### Option B: Ollama Only (Free, Local) — 5 min setup
```bash
# 1. Install & run Ollama
ollama pull qwen2.5:1.5b      # planner model (~1GB)
ollama pull qwen2.5:3b        # responder model (~2GB, optional for better quality)
ollama serve

# 2. Install project
cd langgraph_healthcare_bot
pip install -r requirements.txt

# 3. Configure (defaults already point to Ollama)
cp .env.example .env
# No API key needed! USE_GEMINI_API=false is default.

# 4. Run
streamlit run app.py
```

### Option C: Quick Demo (no setup)
```bash
python3 main.py --demo        # runs with pre-configured example patient
```

---

## Performance: Multi-Metric Fast Paths

Recent improvements enable **instant responses** for common queries:

| Query Type | Latency | Fast-Path? | LLM Involved? |
|---|---|---|---|
| "Load patient NL-9982" | **~40ms** | ✅ Regex | ❌ No |
| "What's my resting heart rate?" | **~150ms** | ✅ Metric | ❌ No |
| "What's my resting HR **and** HRV?" | **~150ms** | ✅ Multi-metric | ❌ No |
| "Show me all my metrics" | **~200ms** | ✅ Full profile | ❌ No |
| "Switch to patient NL-9984" | **~40ms** | ✅ Regex | ❌ No |
| "Complex health question" | **~3–5s** | ❌ | ✅ Yes (reasoning) |

**~450x speedup** for metric queries (80s → 150ms) via deterministic parsing + OR-based search.

---

## Multi-User Support

This version supports multiple patient profiles with instant switching:

```bash
# Load a specific patient
User: "load patient NL-9982"
Bot: "Got it — loading Aryan Sharma (NL-9982). What would you like to know?"

# Query while loaded
User: "What's my resting heart rate and HRV?"
Bot: "Your latest metrics:
  • Resting Heart Rate: 58
  • Heart Rate Variability (HRV): 62"

# Switch to another patient
User: "switch to NL-9984"
Bot: "Got it — loading Neha Gupta (NL-9984). What would you like to know?"
```

Patient data is stored in `data/users.json` with full health profiles (vitals, appointments, allergies, fitness history, etc.).

---

## Recommended Ollama Models

| Model | Size | Speed | Best for |
|---|---|---|---|
| `qwen2.5:1.5b` ✅ | ~1GB | Fast | Planner (intent classification) |
| `qwen2.5:3b` ✅ | ~2GB | Balanced | Responder (synthesis) |
| `llama3.2` | ~4GB | Slower | Better reasoning (if GPU available) |
| `mistral` | ~4GB | Slower | Strong instruction following |
| `phi3:mini` | ~2GB | Very fast | Minimal RAM machines |

**Recommended setup:**
```env
PLANNER_MODEL=qwen2.5:1.5b     # Fast classification
RESPONDER_MODEL=qwen2.5:3b     # Better synthesis
```

Or use single model: `PLANNER_MODEL=llama3.2` (slower but simpler)

---

## Tool Registry

| Tool | Purpose | External call? | Fast-path? |
|---|---|---|---|
| `patient_lookup_tool` | Regex + name matching patient ID lookup | ❌ None | ✅ Yes (~40ms) |
| `user_data_tool` | Multi-user lazy-load + **OR-based chunked search** | ❌ None | ✅ Yes for metrics (~150ms) |
| `web_search_tool` | DuckDuckGo web + news search | ✅ DuckDuckGo (free) | ❌ No |
| `calculator_tool` | Safe AST arithmetic + health presets | ❌ None | ✅ Yes |
| `summariser_tool` | Sentinel — deferred to responder for LLM synthesis | ❌ None | N/A |

### Fast-Path Detection (Planner)

The planner automatically detects and skips LLM for:
1. **Patient lookup** — regex matches `NL-XXXX` or patient names
2. **Metric queries** — keywords like "resting HR", "HRV", "blood pressure" (uses **OR logic** to support multi-metric)
3. **Greeting** — "hello", "hi", "hey"

Example: `"What's my resting heart rate and HRV?"` 
- Detects: metric query + patient loaded ✅
- Extracts keywords: "resting_heart_rate_bpm", "hrv"
- Searches user data with **OR logic**: returns both metrics (no AND requirement)
- Responder formats directly: no LLM needed

### Calculator Presets

| Preset | Inputs |
|---|---|
| `bmi` | weight_kg=78.5, height_m=1.824 |
| `bmr_male` | weight_kg, height_cm, age |
| `max_hr` | age=28 |
| `body_fat_male` | waist_cm, neck_cm, height_cm |

---

## Example Queries

### Single Patient (Aryan Sharma — NL-9982)

| Query | Fast-Path? | Tools Invoked |
|---|---|---|
| "What is my resting heart rate and HRV?" | ✅ | `user_data_tool` (OR-based search) |
| "Show me my VO2 max and blood pressure" | ✅ | `user_data_tool` (multi-metric) |
| "What are my upcoming appointments?" | ✅ | `user_data_tool` |
| "What are my known allergies?" | ✅ | `user_data_tool` |
| "Calculate my BMI" | ✅ | `calculator_tool` (preset: bmi) |
| "What is my max heart rate?" | ✅ | `calculator_tool` (preset: max_hr) |
| "Latest research on wisdom tooth removal" | ❌ | `web_search_tool` (external) |
| "How does my VO2 max compare to my age group?" | ❌ | `user_data_tool` + `web_search_tool` (hybrid reasoning) |

### Multi-User Workflows

| Query | Context | Result |
|---|---|---|
| "load patient NL-9982" | — | Loads Aryan Sharma, context set |
| "What's my resting HR?" | Context: NL-9982 | Returns Aryan's metric |
| "switch to NL-9984" | Context: NL-9982 | Loads Neha Gupta, updates context |
| "Show all my metrics" | Context: NL-9984 | Returns Neha's full profile |

---

## Project Structure

```
langgraph_healthcare_bot/
├── app.py                    # Streamlit UI (multi-user support)
├── main.py                   # CLI entrypoint
├── requirements.txt          # All dependencies (free/open-source)
├── .env.example              # Config: Gemini key (optional) + Ollama settings
├── demo_happy_path.md        # Performance benchmarks & demo script
├── data/
│   ├── users.json            # Multi-user health data (4+ patients with full profiles)
│   └── example.json          # Single-user fallback (Aryan Sharma — NL-9982)
└── src/
    ├── llm_provider.py       # Gemini-first, Ollama-fallback abstraction
    ├── state/
    │   └── graph_state.py    # AgentState TypedDict + FSM enums
    ├── tools/
    │   ├── user_data_tool.py # Multi-user lazy-load + OR-based chunked search
    │   ├── web_search_tool.py# DuckDuckGo with in-memory cache
    │   ├── patient_lookup_tool.py # Regex + name matching for patient ID
    │   └── calculator_tool.py# Safe AST eval + health presets
    ├── agents/
    │   ├── planner.py        # Intent classification + fast-path detection
    │   ├── executor.py       # Recursive task runner + retry logic
    │   └── responder.py      # Metric extraction + LLM synthesis
    └── graph/
        └── workflow.py       # LangGraph StateGraph wiring
```

---

## Environment Variables

### LLM Provider (Choose one setup)

| Variable | Default | Description |
|---|---|---|
| `USE_GEMINI_API` | `false` | Set to `true` to use Gemini (requires API key) |
| `GEMINI_API_KEY` | (empty) | Get from https://aistudio.google.com/apikey |
| `GEMINI_PLANNER_MODEL` | `gemini-2.0-flash` | Gemini model for planner |
| `GEMINI_RESPONDER_MODEL` | `gemini-2.0-flash` | Gemini model for responder |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL (fallback if Gemini not configured) |
| `PLANNER_MODEL` | `qwen2.5:1.5b` | Ollama model for planner |
| `RESPONDER_MODEL` | `qwen2.5:3b` | Ollama model for responder (better quality) |

### Data & Performance Tuning

| Variable | Default | Description |
|---|---|---|
| `MULTI_USER_DATA_PATH` | `data/users.json` | Multi-user health data file |
| `USER_DATA_PATH` | `data/example.json` | Fallback single-user file |
| `CHUNK_SIZE` | `50` | KV pairs per search page (user_data_tool) |
| `USER_DATA_TOP_K` | `20` | Max search results to return |
| `DDG_MAX_RESULTS` | `5` | DuckDuckGo result count |
| `DDG_CONTENT_CHARS` | `600` | Max chars per search result |
| `RESULT_TRUNCATE_CHARS` | `500` | Tool result truncation limit |
| `MAX_TOOL_RESULT_CHARS` | `4000` | Max chars in prompt context |

### Token Limits (LLM Generation)

| Variable | Default | Description |
|---|---|---|
| `PLANNER_NUM_PREDICT` | `512` | Max tokens for planner output (intent + tasks) |
| `RESPONDER_NUM_PREDICT` | `512` | Max tokens for responder output (answer synthesis) |

> **⚠️ Important:** Don't set below 256. The `PATIENT_LOADED` marker is emitted deterministically now, but answer quality depends on token budget.

### Resilience & Debugging

| Variable | Default | Description |
|---|---|---|
| `PLANNER_RETRIES` | `2` | Retry count on LLM failure |
| `PLANNER_BACKOFF_S` | `1.5` | Exponential backoff (seconds) |
| `EXECUTOR_MAX_RETRIES` | `2` | Task executor retry count |
| `GRAPH_RECURSION_LIMIT` | `25` | Max LangGraph recursion depth |
| `LOG_LEVEL` | `INFO` | DEBUG/INFO/WARNING/ERROR |
