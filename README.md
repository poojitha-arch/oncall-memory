# OnCallMemory

An AI incident-response assistant that gets smarter with every outage by pairing **Hindsight** long-term agent memory with **Groq** inference in a single **Streamlit** app.

---

## The Problem

During production incidents, on-call engineers waste critical minutes repeating mitigations that already failed in past outages (such as restarting pods during DB connection-pool exhaustion or flushing Redis during cache eviction storms). Runbooks go stale, tribal knowledge walks out the door, and stateless LLMs give generic textbook checklists instead of what actually worked for *your* stack.

**OnCallMemory** gives your SRE team institutional memory:
- Recalls similar past incidents before generating a response plan.
- Cites exact past incident IDs (`INC-xxx`) and explicitly warns which fixes to **SKIP** because they failed before.
- Retains every new incident outcome (`Worked` / `Didn't work` + minutes to resolve) so future triage gets faster and more accurate.

---

## Architecture

```text
+-------------------------------------------------------------------+
|                        Streamlit UI (app.py)                      |
|  - Memory ON/OFF toggle       - Demo alerts & custom alert box    |
|  - "What the agent remembered" - Outcome feedback (INC-013...)    |
|  - Reflect tab (Team insights) - Learning Curve (time to resolve) |
+---------------------------------+---------------------------------+
                                  |
         +------------------------+------------------------+
         | (1) Plain-Python recall                         | (3) Retain outcome
         v                                                 v
+-------------------------------------------------------------------+
|                  Hindsight Wrapper (memory.py)                    |
|              Bank: "oncall-team" (hindsight-client)               |
|  - recall_similar()  -> client.recall(budget="mid")               |
|  - retain_outcome()  -> client.retain(retain_async=False)         |
|  - reflect_insights()-> client.reflect(budget="low")              |
+---------------------------------+---------------------------------+
                                  |
         (2) Recalled snippets injected into prompt (no tool calling)
                                  v
+-------------------------------------------------------------------+
|                    Groq SRE Agent (agent.py)                      |
|  Primary: openai/gpt-oss-120b  |  Fallback: qwen/qwen3-32b        |
|  3-attempt retry + backoff     |  Structured section parsing      |
+-------------------------------------------------------------------+
```

---

## How Hindsight (`retain`, `recall`, `reflect`) Is Used

All memory operations live in [`memory.py`](memory.py) targeting bank `oncall-team`:

1. **`client.create_bank` (`init_bank`)**: Initializes `oncall-team` with SRE-focused `retain_mission` and `reflect_mission` so extracted memories preserve incident IDs, services, symptoms, working fixes, failed fixes, and resolution minutes.
2. **`client.retain_batch` / `client.retain` (`seed.py` & `retain_outcome`)**:
   - `seed.py` loads 12 historical incidents (`INC-001`–`INC-012`) from `data/incidents.json` via `retain_batch(..., retain_async=False)`, each tagged with its `document_id`, ISO timestamp, and metadata.
   - Post-resolution feedback in the UI calls `retain_outcome()`, storing a new auto-incremented incident (`INC-013`, `INC-014`, ...) synchronously into Hindsight.
3. **`client.recall` (`recall_similar`)**: Runs in plain Python **before** the LLM call (no unreliable LLM function calling). With `budget="mid"` and `max_tokens=2048`, it retrieves relevant past facts and failed fixes, which are both injected into the Groq prompt and rendered in the **"What the agent remembered"** expander.
4. **`client.reflect` (`reflect_insights`)**: Powers the **Reflect** tab's **Team insights** button (`budget="low"`), synthesizing cross-incident patterns and flagging unreliable runbooks across the entire memory bank.

---

## Setup Steps

1. **Create and configure `.env`** from `.env.example`:
   ```bash
   cp .env.example .env
   ```
   Fill in:
   - `HINDSIGHT_BASE_URL` (e.g. `https://api.hindsight.ai` or `http://localhost:8888`)
   - `HINDSIGHT_API_KEY`
   - `GROQ_API_KEY`

2. **Install dependencies** (Python 3.10+):
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify Hindsight connectivity**:
   ```bash
   python test_memory.py
   ```

4. **Seed baseline incidents** (or use the sidebar button in the UI):
   ```bash
   python seed.py
   ```

5. **Run the Streamlit app**:
   ```bash
   streamlit run app.py
   ```

---

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub (`.env` is gitignored so your API keys stay private).
2. Go to [share.streamlit.io](https://share.streamlit.io), click **New app**, and select this repo, branch `main`, and main file `app.py`.
3. Under **Advanced settings → Secrets**, paste your keys:
   ```toml
   HINDSIGHT_BASE_URL = "https://api.hindsight.ai"
   HINDSIGHT_API_KEY = "your_hindsight_api_key_here"
   GROQ_API_KEY = "your_groq_api_key_here"
   ```
4. Click **Deploy!** and click **Load seed incidents into memory** once in the sidebar if deploying against a fresh bank.

---

## 60-Second Hackathon Demo Script

1. **Incident #1 — Unseen alert (generic / cold start)**:
   - Keep **Memory ON/OFF** set to **ON**.
   - Select **(d) Brand-new unseen alert (CoreDNS SERVFAIL burst)** and click **Analyze**.
   - Point out that OnCallMemory honestly reports **No close match found** and gives generic first-response triage instead of hallucinating incident IDs.
2. **Feedback — Teach OnCallMemory**:
   - In **Log Resolution Outcome**, mark **Worked**, enter the fix (`Increased nf_conntrack_max and scaled CoreDNS`), enter `11` minutes, and click **Save outcome to Hindsight** (`INC-013` is retained).
3. **Similar incident answered with citations**:
   - Select **(a) orders-api timeouts + Postgres connection errors** and click **Analyze**.
   - Highlight the **Memory used** badge, **Based on: `INC-001` `INC-005` `INC-009`**, **Skip these (failed before)** warning not to restart pods, and the **"What the agent remembered"** expander.
4. **Toggle Memory OFF — Before/After contrast**:
   - Flip **Memory ON/OFF** in the sidebar to **OFF** and click **Analyze** again on the exact same alert.
   - Show that without Hindsight, the agent loses all `INC-xxx` citations and may recommend generic pod restarts that previously failed.
5. **Reflect & Learning Curve**:
   - Open the **Reflect** tab and click **Team insights** to show Hindsight synthesizing recurring bottlenecks and unreliable runbooks.
   - Open the **Learning Curve** tab to show resolution times dropping chronologically from early 50+ minute outages down to ~14 minutes (plus your newly logged `INC-013`).
