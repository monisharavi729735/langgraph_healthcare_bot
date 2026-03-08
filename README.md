# 🩺 LangGraph Health AI Agent

A production-grade agentic health assistant built with **LangGraph + Ollama** — designed for startup budgets: **zero ongoing API costs, runs entirely on your own machine.**

---

## 💰 Zero-Cost Architecture

| Component | Solution | Cost |
|---|---|---|
| LLM (planner + responder) | Ollama (local) | **$0 forever** |
| Web search | DuckDuckGo (`duckduckgo-search`) | **$0 forever** |
| User data search | In-process chunked keyword search | **$0 forever** |
| Calculations | Python AST safe eval | **$0 forever** |
| UI | Streamlit (open source) | **$0 forever** |
| Hosting (dev) | Localhost | **$0 forever** |

No Anthropic key. No Tavily key. No SerpAPI key. No cloud inference bills.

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

```bash
# 1. Install Ollama (one-time)
#    → https://ollama.com/download (Mac/Linux/Windows)
ollama pull llama3.2          # ~2GB, best all-round model
ollama serve                  # starts local server at localhost:11434

# 2. Clone / unzip project
cd langgraph_health_agent

# 3. Install Python deps
pip install -r requirements.txt

# 4. Configure (no API keys needed)
cp .env.example .env
# Default settings work out of the box

# 5a. Streamlit UI (recommended)
streamlit run app.py          # opens http://localhost:8501

# 5b. CLI
python main.py                # interactive REPL
python main.py -q "What is my VO2 max?"
python main.py --demo
```

---

## Recommended Ollama Models

| Model | Size | Best for |
|---|---|---|
| `llama3.2` ✅ | ~2GB | Best balance of quality and speed |
| `mistral` | ~4GB | Strong instruction following |
| `phi3` | ~2GB | Low RAM machines |
| `gemma2` | ~5GB | Strong reasoning |
| `deepseek-r1` | ~7GB+ | Complex multi-step reasoning |

Switch model in `.env`: `OLLAMA_MODEL=mistral`

---

## Tool Registry

| Tool | Purpose | External call? |
|---|---|---|
| `user_data_tool` | Lazy-load + keyword search health JSON | ❌ None |
| `web_search_tool` | DuckDuckGo web + news search | ✅ DuckDuckGo (free) |
| `calculator_tool` | Safe AST arithmetic + health presets | ❌ None |
| `summariser_tool` | Sentinel — deferred to responder node | ❌ None |

### Calculator Presets

| Preset | Inputs |
|---|---|
| `bmi` | weight_kg=78.5, height_m=1.824 |
| `bmr_male` | weight_kg, height_cm, age |
| `max_hr` | age=28 |
| `body_fat_male` | waist_cm, neck_cm, height_cm |

---

## Example Queries (Aryan Sharma — NL-9982)

| Query | Tools Invoked |
|---|---|
| "What is my resting heart rate and HRV?" | `user_data_tool` |
| "What are my upcoming appointments?" | `user_data_tool` |
| "What are my known allergies?" | `user_data_tool` |
| "Latest research on impacted wisdom tooth" | `web_search_tool` |
| "Calculate my BMI" | `calculator_tool` (preset: bmi) |
| "What is my max heart rate?" | `calculator_tool` (preset: max_hr) |
| "What are my fitness PRs?" | `user_data_tool` |
| "What is my VO2 max and cardiovascular trend?" | `user_data_tool` |

---

## Project Structure

```
langgraph_health_agent/
├── app.py                    # Streamlit UI
├── main.py                   # CLI entrypoint
├── requirements.txt          # all free/open-source
├── .env.example              # no API keys required
├── data/
│   └── example.json          # Aryan Sharma health data (NL-9982)
└── src/
    ├── state/
    │   └── graph_state.py    # AgentState TypedDict + FSM enums
    ├── tools/
    │   ├── user_data_tool.py # lazy-load + chunked keyword search
    │   ├── web_search_tool.py# DuckDuckGo with in-memory cache
    │   └── calculator_tool.py# safe AST eval + health presets
    ├── agents/
    │   ├── planner.py        # Ollama: intent → JSON task list
    │   ├── executor.py       # recursive task runner + retry
    │   └── responder.py      # Ollama: synthesise final answer
    └── graph/
        └── workflow.py       # LangGraph StateGraph wiring
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `llama3.2` | Model name (must be pulled first) |
| `USER_DATA_PATH` | `data/example.json` | Path to health JSON |
| `CHUNK_SIZE` | `50` | KV pairs per search page |
| `DDG_MAX_RESULTS` | `5` | DuckDuckGo result count |
| `LOG_LEVEL` | `INFO` | DEBUG/INFO/WARNING/ERROR |
