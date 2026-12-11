# LangGraph + Lyzr Proxy Agent
 
Run a LangGraph agent with its LLM calls routed through Lyzr Studio. Lyzr acts as the control plane (prompts, traces, model choice). Your agent code doesn't change.
 
The agent is a router. `classify` splits each message into tasks, the sub-agents run them in parallel with their tools, and `synthesize` combines the results into one answer. A message that needs no tools goes straight to `synthesize`. Every LLM call goes through the Lyzr Proxy Agent.

```
user ──► classify ──┬──► research_agent ──┬──► synthesize ──► answer
                    │    web_search, wikipedia, fetch_url
                    │                     │
                    └──► utility_agent ───┘
                         weather, convert_currency, calculator, current_time

LLM calls (classify, sub-agents, synthesize) ──► Lyzr Proxy Agent ──► Gemini
```
 
## 1. Create the Proxy Agent
 
Studio → **Create Proxy Agent**
 
| Field | Value |
|---|---|
| Name | `LangGraph Agent` |
| Description | `LangGraph ReAct agent with tools` |
| System Prompt | leave blank (captured from code on first call) |
| Model | `Google / gemini-4-hydrogen` |
| Endpoint URL | `https://generativelanguage.googleapis.com/v1beta/openai/chat/completions` |
| API Key | your Gemini key (`AIza...`, from aistudio.google.com/apikey) |
| Tags | `langgraph` |
 
Click **Create Proxy Agent** and copy the **Agent ID**.
 
## 2. Configure
 
`.env`:
```
LYZR_API_KEY=agk_...
LYZR_AGENT_ID=6b1bdaf9bb5e34ecf67009ec
```
 
- `LYZR_API_KEY`: your Lyzr key, sent as the Bearer token
- `LYZR_AGENT_ID`: passed as the `model` parameter
 
## 3. Run
 
Requires **Python 3.10+** and **LangChain 1.x / LangGraph 1.x**. If you run it on Python 3.9 or LangChain 0.3, it fails with `ModuleNotFoundError: No module named 'langchain.messages'` or `NameError: name 'AnyMessage' is not defined`.

```
python3 -m venv env                   # use Python 3.10 or newer
source env/bin/activate
pip install -U langchain langgraph langchain-openai python-dotenv httpx ddgs
python agent.py                       # chat (type exit to quit)
python agent.py "convert 250 USD to INR and tell me the weather in Pune"
```

Run `python --version` and `pip show langchain` to check which environment is active.
 
## How it connects
 
`client.py` is the only Lyzr-specific code:
 
```python
llm = init_chat_model(
    os.environ["LYZR_AGENT_ID"],                 # Agent ID = model
    model_provider="openai",
    base_url="https://agent-prod.studio.lyzr.ai/v4",
    api_key=os.environ["LYZR_API_KEY"],
)
```
 
The same pattern works for any OpenAI-compatible framework (CrewAI, OpenAI SDK, LlamaIndex): set `base_url` to Lyzr and `model` to the Agent ID.
 
## Files
 
| File | What it does |
|---|---|
| `client.py` | LLM client pointed at Lyzr |
| `tools.py` | 7 tools, all free APIs with no keys, grouped into `RESEARCH_TOOLS` and `UTILITY_TOOLS` |
| `agent.py` | Router graph (classify → sub-agents → synthesize), the prompts, and a CLI with chat memory |
 
## Tools
 
| Tool | Sub-agent | Source |
|---|---|---|
| `web_search` | research_agent | DuckDuckGo |
| `wikipedia` | research_agent | Wikipedia REST API |
| `fetch_url` | research_agent | HTTP GET, HTML stripped to text |
| `weather` | utility_agent | Open-Meteo |
| `convert_currency` | utility_agent | Frankfurter (ECB rates) |
| `calculator` | utility_agent | safe AST eval |
| `current_time` | utility_agent | zoneinfo |
 
**Add a tool:** write a `@tool` function in `tools.py` and add it to `RESEARCH_TOOLS` or `UTILITY_TOOLS`. In `agent.py`, mention it in that sub-agent's system prompt (in `AGENTS`) and in `ROUTER_PROMPT`, so the router knows to send matching requests there.
 
## Editing the prompt
 
After the first run, the system prompt appears in Studio under the agent and can be edited there without redeploying.

All LLM calls go through the same Lyzr agent, but the code sends three different system prompts: `ROUTER_PROMPT` and one for each sub-agent in `AGENTS`. To change how requests are split or how a sub-agent behaves, edit those prompts in `agent.py`. The `synthesize` step sends no system prompt, because the Lyzr proxy returns empty text for tool-less calls that include one. It puts its instructions in the user message instead.