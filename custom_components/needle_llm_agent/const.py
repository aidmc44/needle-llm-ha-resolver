"""Constants for the Needle LLM Agent integration."""

from __future__ import annotations

DOMAIN = "needle_llm_agent"
DEFAULT_NAME = "Needle LLM Agent"

# Routing telemetry event fired on HA event bus
EVENT_ROUTED = "needle_llm_agent_routed"

# Config keys (initial setup)
CONF_FALLBACK_MODE = "fallback_mode"
CONF_FALLBACK_AGENT_ID = "fallback_agent_id"
FALLBACK_MODE_AGENT = "agent"
FALLBACK_MODE_DIRECT = "direct_llama"

CONF_LLAMA_BASE_URL = "llama_base_url"
CONF_LLAMA_API_KEY = "llama_api_key"
CONF_LLAMA_MODEL = "llama_model"

# Needle mode & sidecar config
CONF_NEEDLE_MODE = "needle_mode"
CONF_NEEDLE_URL = "needle_url"
NEEDLE_MODE_LOCAL = "local"
NEEDLE_MODE_HTTP = "http"

# Options keys (runtime tuning)
CONF_NEEDLE_ENABLED = "needle_enabled"
CONF_CONFIDENCE_THRESHOLD = "confidence_threshold"
CONF_STRICT_GROUNDING = "strict_grounding"
CONF_SKIP_NEEDLE_ON_FOLLOWUP = "skip_needle_on_followup"
CONF_NEEDLE_WEIGHTS_PATH = "needle_weights_path"
CONF_NEEDLE_THREADS = "needle_threads"
CONF_NEEDLE_HTTP_TIMEOUT = "needle_http_timeout"

CONF_PROMPT = "prompt"
CONF_LLM_HASS_API = "llm_hass_api"
CONF_TEMPERATURE = "temperature"
CONF_MAX_TOKENS = "max_tokens"
CONF_LLAMA_TIMEOUT = "llama_timeout"
CONF_STREAMING = "streaming"
CONF_STRIP_THINK_TAGS = "strip_think_tags"

# Defaults
DEFAULT_FALLBACK_MODE = FALLBACK_MODE_AGENT
DEFAULT_FALLBACK_AGENT_ID = ""
DEFAULT_LLAMA_BASE_URL = "http://localhost:8080/v1"
DEFAULT_LLAMA_API_KEY = ""
DEFAULT_LLAMA_MODEL = ""

DEFAULT_NEEDLE_MODE = NEEDLE_MODE_LOCAL
DEFAULT_NEEDLE_URL = "http://localhost:8090"
DEFAULT_NEEDLE_ENABLED = True
DEFAULT_CONFIDENCE_THRESHOLD = 0.55
DEFAULT_STRICT_GROUNDING = True
DEFAULT_SKIP_NEEDLE_ON_FOLLOWUP = True
DEFAULT_NEEDLE_WEIGHTS_PATH = ""
DEFAULT_NEEDLE_THREADS = 0
DEFAULT_NEEDLE_HTTP_TIMEOUT = 10

DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_TOKENS = 2048
DEFAULT_LLAMA_TIMEOUT = 60
DEFAULT_STREAMING = True
DEFAULT_STRIP_THINK_TAGS = True

DEFAULT_PROMPT = (
    "You are a helpful smart home assistant for Home Assistant. "
    "Answer concisely in plain spoken English suitable for voice output. "
    "Use available Home Assistant tools when the user asks to control devices "
    "or inspect home state. Do not invent entity states or actions you did not take."
)

# Safety limits & background cache refresh
MAX_TOOL_ITERATIONS = 10
NEEDLE_MAX_NEW_TOKENS = 96
NEEDLE_REFRESH_INTERVAL_SECONDS = 300  # Check for toolset changes every 5 minutes
NEEDLE_KEEPALIVE_IDLE_SECONDS = 900  # Touch Needle weights after 15 min idle to prevent page eviction
STAGE3_AGENT_TIMEOUT_SECONDS = 30  # Never let a hung Stage 3 LLM wedge a voice satellite
STAGE3_WARMUP_TIMEOUT_SECONDS = 45  # Background KV-cache pre-warm timeout for Stage 3 LLM


def build_stage3_guidance(now_local: object) -> str:
    """Build the date-only Stage 3 system guidance shared by warmup and live requests."""
    date_str = now_local.strftime("%Y-%m-%d (%A)")  # type: ignore[attr-defined]
    return (
        f"Current local date: {date_str}. "
        "Always use this exact current year/date when setting alarms or schedules. "
        "Respond in 1 to 2 short plain spoken sentences with no markdown, "
        "no bullet lists, and no verbose troubleshooting."
    )

# Domains exposed to Needle's compact tool surface
LIGHT_DOMAIN = "light"
CLIMATE_DOMAIN = "climate"
COVER_DOMAIN = "cover"
DEVICE_CONTROL_DOMAINS = ("switch", "fan", "lock", "input_boolean", "media_player")
SCENE_SCRIPT_DOMAINS = ("scene", "script")
STATE_QUERY_DOMAINS = (
    "sensor",
    "binary_sensor",
    "light",
    "switch",
    "fan",
    "climate",
    "cover",
    "lock",
    "media_player",
    "input_boolean",
)
