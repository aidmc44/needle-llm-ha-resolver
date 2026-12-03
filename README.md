<img src="assets/icon.svg" width="64" height="64" alt="">

# Needle LLM Agent for Home Assistant

A **HACS-installable Home Assistant custom integration** (plus an optional lightweight Docker sidecar) that routes voice and text commands through a fast, local 3-stage pipeline:

```text
Home Assistant Built-in Assist  ──►  Cactus Needle 3  ──►  llama.cpp Server
       (Stage 1: instant)          (Stage 2: ~10–30 ms)   (Stage 3: full LLM)
```

- **Stage 1 — Home Assistant Built-in**: Handled natively by Home Assistant whenever **"Prefer handling commands locally"** is enabled on your Assist pipeline.
- **Stage 2 — Cactus Needle 3**: Runs directly inside your Home Assistant container by default (no extra container needed; `cactus-compute` ships Alpine/musl binaries and caches ~35 MB of weights in `/config/.storage/needle_llm_agent/cache`), or optionally in a separate TrueNAS SCALE Docker container (`sidecar/`). Needle maps naturally phrased device control commands and state questions to your **Assist-exposed** entities/areas using grammar-constrained tool calls and a calibrated confidence score.
- **Stage 3 — `llama.cpp` Server**: Any request Needle declines, flags as ungrounded/negated, or scores below your confidence threshold escalates seamlessly to your `llama.cpp` (`llama-server`) OpenAI-compatible API—with streaming TTS support, `<think>...</think>` tag stripping, and Home Assistant Assist tool calling enabled.

---

## Features

- **True 3-stage fallthrough**: HA built-in runs first; Needle handles natural-language smart home controls & status queries without waking your heavy LLM; `llama.cpp` handles complex reasoning, multi-turn chat, and general knowledge.
- **Exposed-only safety boundary**: Needle can only see and act on entities/areas explicitly exposed to Assist in Home Assistant, and every emitted tool call is strictly validated before execution.
- **Dual Needle deployment modes**:
  - **Local (default)**: In-process inside Home Assistant Container (`musllinux` & `manylinux` supported).
  - **External HTTP sidecar**: Optional standalone FastAPI Docker container (`sidecar/`) if you prefer isolating Needle on TrueNAS SCALE.
- **Built for `llama.cpp`**: Auto-normalizes `/v1` URLs, supports optional API keys, auto-discovers model IDs from `/v1/models`, streams responses for faster TTS, and strips `<think>` blocks from reasoning models (Qwen3, DeepSeek-R1, etc.).
- **Live routing visibility**: Fires a `needle_llm_agent_routed` event on every request showing whether Needle or `llama.cpp` handled it, the confidence score, escalation reason, and latency in milliseconds.

---

## Step-by-Step Setup Guide (TrueNAS SCALE + HACS)

### 1. Verify your `llama.cpp` server URL
Make sure your `llama.cpp` Docker container on TrueNAS SCALE is running `llama-server` with an exposed port (commonly `8080`) reachable from your Home Assistant container.

From any machine on your LAN (or inside your HA container shell), check:
```bash
curl http://<YOUR-TRUENAS-IP>:<LLAMA-PORT>/v1/models
```
You should receive JSON listing your loaded model. Note that URL (`http://<YOUR-TRUENAS-IP>:<LLAMA-PORT>/v1`).

> **Tip (TrueNAS SCALE Docker networking):** If Home Assistant and `llama.cpp` are separate TrueNAS Apps, use your TrueNAS host LAN IP and the published port for `llama.cpp` (e.g., `http://192.168.1.50:8080/v1`).

---

### 2. Install Needle LLM Agent into Home Assistant

#### Option A: Via HACS (Recommended)
1. Push or fork this repository to GitHub.
2. In Home Assistant, open **HACS** → **Integrations**.
3. Click the **⋮** menu (top right) → **Custom repositories**.
4. Paste your GitHub repository URL, select category **Integration**, and click **Add**.
5. Search for **Needle LLM Agent**, click **Download**, and **restart Home Assistant**.

#### Option B: Manual install (great for testing before pushing to GitHub)
1. Copy the folder `custom_components/needle_llm_agent` into your Home Assistant config directory on TrueNAS SCALE:
   ```text
   /mnt/<your-pool>/<ha-config-dataset>/custom_components/needle_llm_agent/
   ```
2. Restart your Home Assistant container.

> **First-run note:** On first startup/use in Local mode, Home Assistant installs `cactus-compute` automatically, and Needle downloads its ~1 MB engine binary and ~35 MB `needle3.cact` weights into `/config/.storage/needle_llm_agent/cache` so they persist across container upgrades.

---

### 3. Add and Configure the Integration
1. Go to **Settings → Devices & services → + Add Integration**.
2. Search for **Needle LLM Agent**.
3. Fill in:
   - **llama.cpp Base URL**: e.g., `http://192.168.1.50:8080/v1`
   - **llama.cpp API Key**: leave blank unless you started `llama-server` with `--api-key`
   - **Model Name**: leave blank to auto-detect from `/v1/models`
   - **Needle 3 Execution Mode**: keep **Local (in-process inside Home Assistant)** (or pick **External HTTP Sidecar** if using the optional container below)
4. Click **Submit**.

You can fine-tune everything later via **Settings → Devices & services → Needle LLM Agent → Configure**, including:
- **Needle Confidence Threshold** (default `0.70` — raise to escalate more often to `llama.cpp`, lower to let Needle handle more)
- **Strict Grounding** (default ON — escalates negated or ungrounded tool calls)
- **Skip Needle on multi-turn LLM follow-ups** (default ON — keeps chat follow-ups with `llama.cpp`)
- **Allow `llama.cpp` to control Home Assistant** (default **Assist**)
- **Custom `.cact` weights path** (optional, if you fine-tune Needle on your own home)

---

### 4. Wire the 3-Stage Assist Voice Pipeline
This step activates **Stage 1 (HA Built-in) → Stage 2 (Needle 3) → Stage 3 (`llama.cpp`)**:

1. Go to **Settings → Voice assistants**.
2. Click **+ Add Assistant** (or edit your existing Assist pipeline).
3. Under **Conversation agent**, select **Needle LLM Agent**.
4. **Turn ON** **"Prefer handling commands locally"**.
   - With this enabled, Home Assistant's built-in intent matcher always runs first. Only requests it cannot match are forwarded to Needle LLM Agent.
5. Save the assistant and make it your preferred assistant if desired.

---

### 5. Expose Entities and Areas to Assist
Needle only builds tools for devices you explicitly expose to Assist:
1. Go to **Settings → Voice assistants → Expose**.
2. Expose the lights, switches, fans, locks, thermostats, blinds/covers, media players, scenes, scripts, and sensors you want Needle and `llama.cpp` to control or query.
3. Assign entities to **Areas** (e.g., *Kitchen*, *Living Room*, *Bedroom*) so you can speak room names naturally.

---

### 6. Verify Each Stage Is Working
Open **Developer Tools → Events**, enter `needle_llm_agent_routed` under **Listen to events**, and click **Start listening**. Then open **Assist** and try three prompts:

1. **Stage 1 (HA built-in)**: `"Turn on Kitchen Ceiling"`
   - Executes instantly via HA's local intent matcher; **no** `needle_llm_agent_routed` event fires.
2. **Stage 2 (Needle 3)**: `"Dim the Living Room lights down to 35 percent"` or `"What's the temperature in the Living Room?"`
   - Event fires with `"route": "needle"`, showing `"confidence"` and `"latency_ms"`. Your `llama.cpp` server receives **zero** requests.
3. **Stage 3 (`llama.cpp`)**: `"Why do leaves change color in autumn?"` or `"I'm heading to bed, make the house cozy"`
   - Event fires with `"route": "llama_cpp"` and `"reason"` (e.g., `needle_refusal` or `needle_low_confidence:...`), and your `llama.cpp` server streams the response (calling HA Assist tools if needed).

---

## Optional: Running Needle 3 as a Separate TrueNAS SCALE Container

If you prefer running Needle 3 outside Home Assistant's Python environment, this repo includes a ready-to-build sidecar in [`sidecar/`](sidecar/):

```bash
cd sidecar
docker compose up -d --build
```

- Exposes `GET /health` and `POST /v1/route` on port `8090`.
- Mount `/cache` to a persistent TrueNAS dataset (e.g., `/mnt/tank/apps/needle/cache`) so weights survive rebuilds.
- In Home Assistant → **Needle LLM Agent → Configure**, switch **Needle 3 Execution Mode** to **External HTTP Sidecar Container** and set **External Needle Sidecar URL** to `http://<YOUR-TRUENAS-IP>:8090`.

---

## Development & Running Tests

```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -v
ruff check custom_components sidecar tests
```
