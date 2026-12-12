"""Dynamic compact toolset builder, validator, and executor for Cactus Needle 3."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from homeassistant.components import conversation
from homeassistant.components.homeassistant.exposed_entities import async_should_expose
from homeassistant.core import Context, HomeAssistant, State
from homeassistant.helpers import (
    area_registry as ar,
)
from homeassistant.helpers import (
    device_registry as dr,
)
from homeassistant.helpers import (
    entity_registry as er,
)
from homeassistant.util import dt as dt_util

from .const import (
    CLIMATE_DOMAIN,
    COVER_DOMAIN,
    DEVICE_CONTROL_DOMAINS,
    LIGHT_DOMAIN,
    SCENE_SCRIPT_DOMAINS,
    STATE_QUERY_DOMAINS,
)

_LOGGER = logging.getLogger(__name__)

# Standard spoken light color presets mapped to HA light.turn_on params
COLOR_MAP: dict[str, dict[str, Any]] = {
    "warm white": {"color_temp_kelvin": 2700},
    "cool white": {"color_temp_kelvin": 5000},
    "white": {"color_temp_kelvin": 4000},
    "red": {"rgb_color": [255, 0, 0]},
    "orange": {"rgb_color": [255, 140, 0]},
    "yellow": {"rgb_color": [255, 220, 0]},
    "green": {"rgb_color": [0, 255, 0]},
    "cyan": {"rgb_color": [0, 255, 255]},
    "blue": {"rgb_color": [0, 80, 255]},
    "purple": {"rgb_color": [160, 32, 240]},
    "pink": {"rgb_color": [255, 105, 180]},
}

NEEDLE_SYSTEM_BASE = (
    "Map each explicit supported home action or device status question to one declared call; "
    "never duplicate a call. Do not guess missing targets or values. "
    "Unsupported, ambiguous, general knowledge, chat, and negated requests return no call."
)

# Keep Needle 3's byte-level grammar compact so CPU decoding stays fast & confident
MAX_DEVICE_TARGETS = 24
MAX_STATE_TARGETS = 20
MAX_VOLUME_STEPS = 20

# Home Assistant MediaPlayerEntityFeature bit flags
MEDIA_FEATURE_VOLUME_SET = 4
MEDIA_FEATURE_VOLUME_STEP = 1024

_NUMBER_WORDS: dict[int, str] = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
    11: "eleven",
    12: "twelve",
    13: "thirteen",
    14: "fourteen",
    15: "fifteen",
    16: "sixteen",
    17: "seventeen",
    18: "eighteen",
    19: "nineteen",
    20: "twenty",
}
_WORD_TO_NUMBER: dict[str, int] = {w: n for n, w in _NUMBER_WORDS.items()}

_HOUR_WORDS: dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}
_MINUTE_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
}
_MINUTE_SINGLES: dict[str, int] = {
    **_WORD_TO_NUMBER,
}


def _parse_spoken_minute_phrase(phrase: str) -> int | None:
    """Parse spoken English minute phrases like 'fifty', 'oh five', 'thirty five'."""
    parts = phrase.strip().lower().split()
    if not parts:
        return None
    if len(parts) == 1:
        tok = parts[0]
        if tok in _MINUTE_TENS:
            return _MINUTE_TENS[tok]
        if tok in _MINUTE_SINGLES and 1 <= _MINUTE_SINGLES[tok] <= 19:
            return _MINUTE_SINGLES[tok]
        return None
    if len(parts) == 2:
        first, second = parts
        if first in ("oh", "o") and second in _HOUR_WORDS and _HOUR_WORDS[second] <= 9:
            return _HOUR_WORDS[second]
        if first in _MINUTE_TENS and second in _HOUR_WORDS and _HOUR_WORDS[second] <= 9:
            return _MINUTE_TENS[first] + _HOUR_WORDS[second]
    return None


def normalize_spoken_times(text: str) -> str:
    """Normalize Whisper/STT clock-time artifacts into standard `H:MM am/pm` form.

    Fixes common ASR formats that confuse both Needle 3 and Qwen:
    - Dot-separated times: "4.50am", "4.30 a.m.", "alarm for 4.50" -> "4:50 am", "4:30 am"
    - Literal "colon": "4 colon 50 a.m." -> "4:50 am"
    - Squished 3-4 digit times in time/alarm context: "the 430 alarm", "for 450 am" -> "4:30", "4:50 am"
    - Spoken clock words in alarm context: "half past 4", "quarter to 5", "four fifty am"
    """
    if not text:
        return text

    out = text

    # 1. "4 colon 50 a.m." / "4 colon 50" -> "4:50 am" / "4:50"
    def _colon_word(m: re.Match[str]) -> str:
        h, mins, mer = int(m.group(1)), m.group(2), m.group(3)
        mer_clean = f" {mer.replace('.', '').lower()}" if mer else ""
        return f"{h}:{mins}{mer_clean}"

    out = re.sub(
        r"\b([01]?\d|2[0-3])\s+colon\s+([0-5]\d)(?:\s*([ap]\.?m(?:\.(?!\w)|\b)))?",
        _colon_word,
        out,
        flags=re.IGNORECASE,
    )

    # 2. Dot-separated times with explicit am/pm: "4.50am", "4.30 a.m." -> "4:50 am"
    def _dot_meridiem(m: re.Match[str]) -> str:
        h, mins, mer = int(m.group(1)), m.group(2), m.group(3).replace(".", "").lower()
        return f"{h}:{mins} {mer}"

    out = re.sub(
        r"\b(1[0-2]|0?[1-9])\.([0-5]\d)\s*([ap]\.?m(?:\.(?!\w)|\b))",
        _dot_meridiem,
        out,
        flags=re.IGNORECASE,
    )

    # 3. Dot-separated times in explicit alarm/clock context without am/pm ("alarm for 4.50", "the 4.30 alarm")
    if re.search(r"\b(alarm|wake\s+me|a\.?m\.?|p\.?m\.?)\b", out, re.IGNORECASE):
        out = re.sub(
            r"\b(for|at|the|my|to|until|til)\s+(1[0-2]|2[0-3]|0?[1-9])\.([0-5]\d)\b",
            lambda m: f"{m.group(1)} {int(m.group(2))}:{m.group(3)}",
            out,
            flags=re.IGNORECASE,
        )

    # 4. Squished 3- or 4-digit times with am/pm ("450am", "1130 pm") -> "4:50 am", "11:30 pm"
    def _squished_meridiem(m: re.Match[str]) -> str:
        raw_digits, mer = m.group(1), m.group(2).replace(".", "").lower()
        h = int(raw_digits[:-2])
        mins = raw_digits[-2:]
        if 1 <= h <= 12 and 0 <= int(mins) <= 59:
            return f"{h}:{mins} {mer}"
        return m.group(0)

    out = re.sub(
        r"\b(\d{3,4})\s*([ap]\.?m(?:\.(?!\w)|\b))",
        _squished_meridiem,
        out,
        flags=re.IGNORECASE,
    )

    # 5. Squished 3- or 4-digit times in alarm context ("Cancel the 430 alarm", "alarm for 450")
    if re.search(r"\b(alarm|wake\s+me)\b", out, re.IGNORECASE):
        def _squished_alarm(m: re.Match[str]) -> str:
            prefix, raw_digits = m.group(1), m.group(2)
            h = int(raw_digits[:-2])
            mins = raw_digits[-2:]
            if 1 <= h <= 12 and 0 <= int(mins) <= 59:
                return f"{prefix} {h}:{mins}"
            return m.group(0)

        out = re.sub(
            r"\b(for|at|the|my)\s+(\d{3,4})\b",
            _squished_alarm,
            out,
            flags=re.IGNORECASE,
        )

        # 6. "half past 4" / "quarter past 4" / "quarter to 5"
        hour_pat = r"(?:1[0-2]|[1-9]|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"

        def _parse_h(tok: str) -> int:
            return int(tok) if tok.isdigit() else _HOUR_WORDS[tok.lower()]

        out = re.sub(
            rf"\bhalf\s+past\s+({hour_pat})\b",
            lambda m: f"{_parse_h(m.group(1))}:30",
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(
            rf"\bquarter\s+(?:past|after)\s+({hour_pat})\b",
            lambda m: f"{_parse_h(m.group(1))}:15",
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(
            rf"\bquarter\s+(?:to|til|till|of|before)\s+({hour_pat})\b",
            lambda m: f"{((_parse_h(m.group(1)) - 2) % 12) + 1}:45",
            out,
            flags=re.IGNORECASE,
        )

        # 7. Spoken hour + minute words ("four fifty am", "seven thirty", "eight oh five")
        min_word_pat = (
            r"(?:(?:oh|o)\s+(?:one|two|three|four|five|six|seven|eight|nine)"
            r"|(?:twenty|thirty|forty|fifty)(?:\s+(?:one|two|three|four|five|six|seven|eight|nine))?"
            r"|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)"
        )

        def _spoken_hm(m: re.Match[str]) -> str:
            h = _parse_h(m.group(1))
            mins = _parse_spoken_minute_phrase(m.group(2))
            if mins is None:
                return m.group(0)
            mer = m.group(3)
            mer_clean = f" {mer.replace('.', '').lower()}" if mer else ""
            return f"{h}:{mins:02d}{mer_clean}"

        out = re.sub(
            rf"\b({hour_pat})\s+({min_word_pat})(?:\s*([ap]\.?m(?:\.(?!\w)|\b)))?",
            _spoken_hm,
            out,
            flags=re.IGNORECASE,
        )

    # Clean standard "4:50 a.m." / "4:50am" -> consistent "4:50 am"
    out = re.sub(
        r"\b([01]?\d|2[0-3]):([0-5]\d)\s*([ap])\.?m(?:\.(?!\w)|\b)",
        lambda m: f"{int(m.group(1))}:{m.group(2)} {m.group(3).lower()}m",
        out,
        flags=re.IGNORECASE,
    )
    return out


def _extract_explicit_clock_time(user_text: str) -> tuple[int, int, str | None] | None:
    """Extract an explicit `H:MM [am/pm]` clock time from normalized text if present."""
    m = re.search(
        r"\b([01]?\d|2[0-3]):([0-5]\d)(?:\s*([ap])\.?m\.?)?\b",
        user_text.lower(),
    )
    if not m:
        return None
    h = int(m.group(1))
    mins = int(m.group(2))
    mer = f"{m.group(3)}m" if m.group(3) else None
    return h, mins, mer


def _extract_volume_steps(user_text: str) -> int | None:
    """Deterministically extract an explicit volume step count (1..20) from spoken/typed text."""
    lowered = user_text.lower()
    # Match "by 5", "by five", "5 steps", "five ticks", "up 4", "down 3"
    patterns = (
        r"\bby\s+(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)\b",
        r"\b(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)\s+(?:steps?|times?|notches?|ticks?|levels?|clicks?|points?)\b",
        r"\b(?:up|down|louder|quieter|softer)\s+(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)\b",
    )
    for pat in patterns:
        m = re.search(pat, lowered)
        if not m:
            continue
        tok = m.group(1)
        val = int(tok) if tok.isdigit() else _WORD_TO_NUMBER.get(tok)
        if val is not None and 1 <= val <= MAX_VOLUME_STEPS:
            return val
    return None


def toolset_matches_trigger(toolset: NeedleToolset, user_text: str) -> bool:
    """Return True if any regex-triggered tool in toolset matches user_text."""
    if not user_text:
        return False
    for tool in toolset.tools:
        for pattern in tool.get("triggers") or ():
            if re.search(pattern, user_text, re.IGNORECASE):
                return True
    return False


_HOME_CONTEXT_RE = re.compile(
    r"\b("
    r"lights?|lamps?|bulbs?|fixtures?|brightness|dim(?:mer|med)?|"
    r"switch(?:es)?|plugs?|outlets?|fans?|locks?|unlock|doors?|"
    r"thermostats?|ac|air\s+conditioner|heat(?:er|ing)?|cool(?:ing)?|hvac|degrees?|"
    r"blinds?|shades?|curtains?|garage|covers?|"
    r"tvs?|television|speakers?|displays?|mirror|media|"
    r"scenes?|scripts?|alarms?|wake\s+me|"
    r"volume|mute|unmute|louder|quieter|softer|"
    r"temperature|humidity|battery|sensors?|motion|"
    r"turn\s+(?:on|off)|switch\s+(?:on|off)|shut\s+off|power\s+(?:on|off)|"
    r"dark|bright|cold|hot|warm|chilly|freezing"
    r")\b",
    re.IGNORECASE,
)

_NON_HOME_QUERY_RE = re.compile(
    r"^(?:"
    r"(?:why|who|where|when|explain|define|describe|compare|summarize|translate|calculate|convert|solve)\b|"
    r"(?:what(?:'s|\s+is|\s+are|\s+was|\s+were|\s+does|\s+do|\s+did))\b|"
    r"(?:how\s+(?:do|does|did|many|much|far|tall|old|long|to|come))\b|"
    r"(?:tell\s+me|give\s+me|write\s+me|write\s+a|recommend|suggest|can\s+you\s+explain|do\s+you\s+know)\b"
    r")"
    r"|\b(?:"
    r"weather|forecast|news|wikipedia|restaurants?|nearby|near\s+me|directions|"
    r"recipes?|jokes?|story|stories|poems?|capital\s+of|population\s+of|history\s+of|meaning\s+of"
    r")\b",
    re.IGNORECASE,
)

_UNSUPPORTED_ALARM_MUTATION_RE = re.compile(
    r"\b(cancel|delete|remove|clear|change|move|list|show|what|stop|dismiss|snooze|turn\s+off|is\s+there|do\s+i\s+have|when(?:'s|\s+is))\b.*\balarms?\b"
    r"|\balarms?\b.*\b(cancel|delete|remove|clear|list|stop|dismiss|snooze|off)\b",
    re.IGNORECASE,
)


def is_obvious_non_home_query(toolset: NeedleToolset, user_text: str) -> bool:
    """Return True when an utterance clearly belongs in Stage 3 without waiting on Needle.

    Never bypasses Needle if any exposed entity/area name or home-control keyword is mentioned,
    except for alarm mutations Needle does not implement (cancel/delete/list alarms).
    """
    if not user_text:
        return False

    # Needle only sets alarms (not cancel/delete/list) -> send those straight to Stage 3
    if _UNSUPPORTED_ALARM_MUTATION_RE.search(user_text):
        return True

    if toolset_matches_trigger(toolset, user_text):
        return False

    if _HOME_CONTEXT_RE.search(user_text):
        return False

    lowered = user_text.lower()
    for mapping in toolset.target_map.values():
        for label in mapping:
            clean_label = label.strip().lower()
            if len(clean_label) >= 3 and re.search(rf"\b{re.escape(clean_label)}\b", lowered):
                return False

    return bool(_NON_HOME_QUERY_RE.search(user_text))


_ALARM_MUTATION_GUARD_RE = re.compile(
    r"\b("
    r"set\s+(?:an?|the|my|another|new)\s+alarms?|"
    r"add|create|schedule|cancel|delete|remove|clear|change|move|"
    r"stop|dismiss|snooze|turn\s+off|wake\s+me"
    r")\b",
    re.IGNORECASE,
)

_ALARM_QUERY_RE = re.compile(
    r"\b(?:what|which)\s+alarms?\b"
    r"|\b(when(?:'s|\s+is|\s+are)|what\s+time(?:'s|\s+is|\s+are)|"
    r"list|show|check|tell\s+me)\b.*\balarms?\b"
    r"|\b(do\s+i\s+have|is\s+there|are\s+there|any)\b.*\balarms?\b"
    r"|\bmy\s+(?:next\s+)?alarms?\b.*\b(set\s+for|scheduled\s+for|ring|go\s+off)\b",
    re.IGNORECASE,
)

_ALARM_EXISTENCE_CHECK_RE = re.compile(
    r"^\s*(?:do\s+i\s+have|is\s+there|are\s+there)\b",
    re.IGNORECASE,
)


def _format_alarm_dt(dt_local: datetime, now_local: datetime) -> str:
    """Format a local alarm datetime into crisp spoken English."""
    h12 = dt_local.hour % 12 or 12
    ampm = "AM" if dt_local.hour < 12 else "PM"
    time_str = f"{h12}:{dt_local.minute:02d} {ampm}"
    if dt_local.date() == now_local.date():
        day_str = "today"
    elif dt_local.date() == (now_local + timedelta(days=1)).date():
        day_str = "tomorrow"
    else:
        day_str = f"{dt_local.strftime('%A, %B')} {dt_local.day}"
    return f"{time_str} {day_str}"


def _extract_queried_alarm_time(user_text: str) -> tuple[int, int | None, str | None] | None:
    """Extract an optional queried time from phrases like 'Is there an alarm for 7?' or '7:30 am'."""
    hm = _extract_explicit_clock_time(user_text)
    if hm is not None:
        return hm[0], hm[1], hm[2]
    m = re.search(
        r"\b(?:for|at)\s+(1[0-2]|0?[1-9]|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
        r"(?:\s*([ap])\.?m(?:\.(?!\w)|\b))?",
        user_text.lower(),
    )
    if not m:
        return None
    tok = m.group(1)
    hour = int(tok) if tok.isdigit() else _HOUR_WORDS[tok]
    mer = f"{m.group(2)}m" if m.group(2) else None
    return hour, None, mer


def _alarm_matches_query(
    dt_local: datetime,
    q_hour: int,
    q_minute: int | None,
    q_mer: str | None,
) -> bool:
    """Return True if a local alarm matches the queried hour/minute/meridiem."""
    if q_minute is not None and dt_local.minute != q_minute:
        return False
    if q_mer == "am":
        expected_h = 0 if q_hour == 12 else q_hour
        return dt_local.hour == expected_h
    if q_mer == "pm":
        expected_h = 12 if q_hour == 12 else (q_hour + 12 if q_hour < 12 else q_hour)
        return dt_local.hour == expected_h
    # No am/pm spoken -> match either 12h clock hour or exact 24h hour
    return (dt_local.hour % 12 or 12) == (q_hour % 12 or 12)


def try_handle_alarm_query(hass: HomeAssistant, user_text: str) -> str | None:
    """Deterministically answer read-only alarm status queries from sensor.next_alarm in <1 ms."""
    if not user_text:
        return None
    if _ALARM_MUTATION_GUARD_RE.search(user_text):
        return None
    if not _ALARM_QUERY_RE.search(user_text):
        return None

    st = hass.states.get("sensor.next_alarm")
    if st is None:
        return None

    raw_times = st.attributes.get("alarm_times")
    candidates: list[str] = []
    if isinstance(raw_times, (list, tuple)):
        candidates = [str(x) for x in raw_times if x]
    elif st.state not in ("unknown", "unavailable", "none", ""):
        candidates = [str(st.state)]

    now_local = dt_util.now()
    parse_fn = getattr(dt_util, "parse_datetime", None)
    as_local_fn = getattr(dt_util, "as_local", None)
    parsed: list[datetime] = []
    for raw in candidates:
        dt_val = parse_fn(raw) if callable(parse_fn) else None
        if dt_val is None:
            try:
                dt_val = datetime.fromisoformat(raw)
            except ValueError:
                continue
        if dt_val.tzinfo is not None:
            dt_local = (
                as_local_fn(dt_val)
                if callable(as_local_fn)
                else dt_val.astimezone(now_local.tzinfo)
            )
        else:
            dt_local = dt_val.replace(tzinfo=now_local.tzinfo)
        if dt_local >= now_local - timedelta(minutes=1):
            parsed.append(dt_local)
    parsed.sort()

    is_yes_no = bool(_ALARM_EXISTENCE_CHECK_RE.search(user_text))
    queried_time = _extract_queried_alarm_time(user_text) if is_yes_no else None

    if not parsed:
        return "No, you have no active alarms set." if is_yes_no else "You have no active alarms set."

    formatted = [_format_alarm_dt(dt_l, now_local) for dt_l in parsed]

    if queried_time is not None:
        q_h, q_m, q_mer = queried_time
        matched = [
            _format_alarm_dt(dt_l, now_local)
            for dt_l in parsed
            if _alarm_matches_query(dt_l, q_h, q_m, q_mer)
        ]
        if matched:
            return f"Yes, you have an alarm set for {matched[0]}."
        return f"No, you don't have an alarm for that time. Your next alarm is set for {formatted[0]}."

    if len(formatted) == 1:
        if is_yes_no:
            return f"Yes, you have an alarm set for {formatted[0]}."
        return f"Your alarm is set for {formatted[0]}."

    joined = ", ".join(formatted[:-1]) + f" and {formatted[-1]}"
    if is_yes_no:
        return f"Yes, you have {len(formatted)} alarms set: {joined}."
    return f"You have {len(formatted)} alarms set: {joined}."


@dataclass(frozen=True)
class TargetRef:
    """Concrete Home Assistant target resolved from a Needle enum label."""

    label: str
    entity_ids: tuple[str, ...]
    domains: tuple[str, ...]
    area_id: str | None = None


@dataclass(frozen=True)
class NeedleToolset:
    """Compact JSON-schema toolset plus deterministic lookup tables."""

    tools: list[dict[str, Any]]
    target_map: dict[str, dict[str, TargetRef]]
    system_facts: str
    fingerprint: str
    temp_unit: str
    default_thermostat: TargetRef | None = None
    alarm_backend: str | None = None  # "script.set_wake_up_alarm" or "wake_up_alarm.add_alarm"


@dataclass(frozen=True)
class ResolvedAction:
    """A validated Needle tool call ready to execute against Home Assistant."""

    tool_name: str
    arguments: dict[str, Any]
    target: TargetRef | None
    kind: str  # "service" or "state_query"
    service_calls: tuple[tuple[str, str, dict[str, Any]], ...] = field(default_factory=tuple)
    summary_text: str = ""


def _normalize_label(raw: str) -> str:
    """Clean a friendly entity or area name into a concise Needle enum value."""
    return " ".join(raw.strip().split())


def _is_fahrenheit(hass: HomeAssistant) -> bool:
    """Return True if Home Assistant is configured to use Fahrenheit."""
    unit = getattr(hass.config.units, "temperature_unit", "°C")
    return "F" in str(unit).upper()


def _get_entity_area_name(
    entity_id: str,
    ent_reg: er.EntityRegistry,
    dev_reg: dr.DeviceRegistry,
    area_reg: ar.AreaRegistry,
) -> tuple[str | None, str | None]:
    """Return (area_id, area_name) for an entity, checking entity then device registry."""
    ent_entry = ent_reg.async_get(entity_id)
    area_id: str | None = None
    if ent_entry is not None:
        area_id = ent_entry.area_id
        if area_id is None and ent_entry.device_id:
            dev_entry = dev_reg.async_get(ent_entry.device_id)
            if dev_entry is not None:
                area_id = dev_entry.area_id
    if area_id:
        area = area_reg.async_get_area(area_id)
        if area is not None and area.name:
            return area_id, _normalize_label(area.name)
    return None, None


def _register_targets(
    entities: list[tuple[State, str | None, str | None]],
    *,
    include_areas: bool = True,
) -> dict[str, TargetRef]:
    """Build a unique label -> TargetRef map for a set of exposed entities and their areas."""
    by_label: dict[str, list[tuple[str, str]]] = {}
    by_area: dict[str, tuple[str, list[tuple[str, str]]]] = {}

    # Count raw names to disambiguate collisions cleanly
    name_counts: dict[str, int] = {}
    for state, _area_id, _area_name in entities:
        name = _normalize_label(state.attributes.get("friendly_name") or state.entity_id)
        key = name.lower()
        name_counts[key] = name_counts.get(key, 0) + 1

    for state, area_id, area_name in entities:
        domain = state.domain
        base_name = _normalize_label(state.attributes.get("friendly_name") or state.entity_id)
        if name_counts[base_name.lower()] > 1 and area_name:
            label = f"{area_name} {base_name}"
        elif name_counts[base_name.lower()] > 1:
            label = state.entity_id
        else:
            label = base_name

        by_label.setdefault(label, []).append((state.entity_id, domain))
        if include_areas and area_id and area_name:
            if area_name not in by_area:
                by_area[area_name] = (area_id, [])
            by_area[area_name][1].append((state.entity_id, domain))

    targets: dict[str, TargetRef] = {}
    # Area targets first (if an area has multiple entities, or even 1, users often speak the room name)
    for area_name, (area_id, items) in sorted(by_area.items(), key=lambda kv: kv[0].lower()):
        eids = tuple(sorted({eid for eid, _ in items}))
        doms = tuple(sorted({dom for _, dom in items}))
        targets[area_name] = TargetRef(
            label=area_name,
            entity_ids=eids,
            domains=doms,
            area_id=area_id,
        )

    for label, items in sorted(by_label.items(), key=lambda kv: kv[0].lower()):
        if label in targets:
            continue
        eids = tuple(sorted({eid for eid, _ in items}))
        doms = tuple(sorted({dom for _, dom in items}))
        targets[label] = TargetRef(label=label, entity_ids=eids, domains=doms)

    return targets


def _detect_alarm_backend(hass: HomeAssistant) -> str | None:
    """Detect whether Home Assistant has the wake_up_alarm integration available."""
    services_obj = getattr(hass, "services", None)
    has_service = getattr(services_obj, "has_service", None)
    if callable(has_service) and has_service("wake_up_alarm", "add_alarm"):
        return "wake_up_alarm.add_alarm"
    if hass.states.get("sensor.next_alarm") is not None:
        return "wake_up_alarm.add_alarm"
    if hass.states.get("script.set_wake_up_alarm") is not None:
        return "wake_up_alarm.add_alarm"
    return None


def _script_has_required_fields(hass: HomeAssistant, entity_id: str) -> bool:
    """Return True if a script declares input fields (so Needle should not invoke it bare)."""
    if not entity_id.startswith("script."):
        return False
    # 1. Check HA Script EntityComponent (stores ScriptEntity.fields)
    data = getattr(hass, "data", None)
    if isinstance(data, dict):
        script_comp = data.get("script")
        get_entity = getattr(script_comp, "get_entity", None)
        if callable(get_entity):
            script_ent = get_entity(entity_id)
            if script_ent is not None and getattr(script_ent, "fields", None):
                return True
    # 2. Check registered service schema if present
    services_obj = getattr(hass, "services", None)
    if services_obj is not None:
        raw_services = getattr(services_obj, "_services", None)
        if isinstance(raw_services, dict):
            svc_obj = raw_services.get("script", {}).get(entity_id.split(".", 1)[1])
            schema = getattr(svc_obj, "schema", None)
            if schema is not None:
                schema_dict = getattr(schema, "schema", None)
                if isinstance(schema_dict, dict) and len(schema_dict) > 0:
                    return True
    # 3. Check state attributes fallback
    st = hass.states.get(entity_id)
    return bool(st is not None and st.attributes.get("fields"))


def build_needle_toolset(hass: HomeAssistant) -> NeedleToolset:
    """Build compact Needle 3 JSON-schema tools from Assist-exposed HA entities."""
    ent_reg = er.async_get(hass)
    dev_reg = dr.async_get(hass)
    area_reg = ar.async_get(hass)

    lights: list[tuple[State, str | None, str | None]] = []
    devices: list[tuple[State, str | None, str | None]] = []
    climates: list[tuple[State, str | None, str | None]] = []
    covers: list[tuple[State, str | None, str | None]] = []
    scenes_scripts: list[tuple[State, str | None, str | None]] = []
    queryable: list[tuple[State, str | None, str | None]] = []

    for state in hass.states.async_all():
        entity_id = state.entity_id
        if not async_should_expose(hass, conversation.DOMAIN, entity_id):
            continue

        area_id, area_name = _get_entity_area_name(entity_id, ent_reg, dev_reg, area_reg)
        item = (state, area_id, area_name)
        domain = state.domain

        if domain == LIGHT_DOMAIN:
            lights.append(item)
        elif domain in DEVICE_CONTROL_DOMAINS:
            devices.append(item)
        elif domain == CLIMATE_DOMAIN:
            climates.append(item)
        elif domain == COVER_DOMAIN:
            covers.append(item)
        elif domain in SCENE_SCRIPT_DOMAINS:
            if domain == "script" and _script_has_required_fields(hass, entity_id):
                continue
            scenes_scripts.append(item)

        if domain in STATE_QUERY_DOMAINS:
            queryable.append(item)

    tools: list[dict[str, Any]] = []
    target_map: dict[str, dict[str, TargetRef]] = {}
    use_f = _is_fahrenheit(hass)
    temp_unit = "°F" if use_f else "°C"
    min_temp, max_temp = (50, 90) if use_f else (10, 32)
    default_thermostat: TargetRef | None = None

    # 1. Lights
    if lights:
        light_targets = _register_targets(lights, include_areas=True)
        target_map["control_lights"] = light_targets
        tools.append(
            {
                "name": "control_lights",
                "description": (
                    "Turn lights on or off, dim to a brightness percentage, or set light color. "
                    "A color request implies action on. Only use for lights."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target": {
                            "type": "string",
                            "enum": list(light_targets.keys()),
                            "description": "Exposed light or room name.",
                        },
                        "action": {
                            "type": "string",
                            "enum": ["on", "off", "dim"],
                            "description": "Light action.",
                        },
                        "brightness_percent": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 100,
                            "description": "Brightness 0 to 100 when dimming or setting brightness.",
                        },
                        "color": {
                            "type": "string",
                            "enum": list(COLOR_MAP.keys()),
                            "description": "Light color; include only when explicitly stated.",
                        },
                    },
                    "required": ["target", "action"],
                },
            }
        )

    # 2. General devices (switches, fans, locks, input_boolean, media_player)
    if devices:
        dev_targets = _register_targets(devices, include_areas=True)
        if len(dev_targets) > MAX_DEVICE_TARGETS:
            # Prefer areas first, then TVs/media players/locks/fans, then shortest primary names
            priority_dev_domains = {"media_player", "lock", "fan"}
            sorted_dev = sorted(
                dev_targets.items(),
                key=lambda kv: (
                    kv[1].area_id is None,
                    not bool(set(kv[1].domains) & priority_dev_domains),
                    len(kv[0]),
                    kv[0].lower(),
                ),
            )[:MAX_DEVICE_TARGETS]
            dev_targets = dict(sorted_dev)
        target_map["control_device"] = dev_targets
        exposed_dev_domains = {s.domain for s, _, _ in devices}
        actions: list[str] = []
        if exposed_dev_domains & {"switch", "fan", "input_boolean", "media_player"}:
            actions.extend(["on", "off"])
        if "lock" in exposed_dev_domains:
            actions.extend(["lock", "unlock"])
        if "media_player" in exposed_dev_domains:
            actions.extend(["play", "pause", "stop"])

        dev_props: dict[str, Any] = {
            "target": {
                "type": "string",
                "enum": list(dev_targets.keys()),
                "description": "Exposed device or room name.",
            },
            "action": {
                "type": "string",
                "enum": actions,
                "description": "Action to perform on the device.",
            },
        }
        if "fan" in exposed_dev_domains:
            dev_props["speed_percent"] = {
                "type": "integer",
                "minimum": 0,
                "maximum": 100,
                "description": "Fan speed percentage 0 to 100; include only when stated.",
            }

        tools.append(
            {
                "name": "control_device",
                "description": (
                    "Control switches, fans, locks, TVs, or media players "
                    "(power and playback). For volume or mute, use adjust_volume. "
                    "Never use for lights, thermostats, or blinds/covers."
                ),
                "parameters": {
                    "type": "object",
                    "properties": dev_props,
                    "required": ["target", "action"],
                },
            }
        )

    # 2b. Dedicated triggered Volume Control for all exposed TVs & media players
    media_players = [item for item in devices if item[0].domain == "media_player"]
    if media_players:
        mp_targets = _register_targets(media_players, include_areas=True)
        target_map["adjust_volume"] = mp_targets
        tools.append(
            {
                "name": "adjust_volume",
                "description": (
                    "Turn TV or speaker volume up or down by a number of steps, or mute/unmute it. "
                    "Omit steps unless a number is explicitly stated."
                ),
                "triggers": [
                    r"\bvolume\b",
                    r"\b(louder|quieter|softer)\b",
                    r"\b(mute|unmute)\b",
                ],
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target": {
                            "type": "string",
                            "enum": list(mp_targets.keys()),
                            "description": "Exposed TV, speaker, or room name.",
                        },
                        "action": {
                            "type": "string",
                            "enum": ["up", "down", "mute", "unmute"],
                            "description": "Volume direction or mute action.",
                        },
                        "steps": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": MAX_VOLUME_STEPS,
                            "description": "Number of volume steps (1 to 20); omit if not stated.",
                        },
                    },
                    "required": ["target", "action"],
                },
            }
        )

    # 3. Climate / Thermostat
    if climates:
        climate_targets = _register_targets(climates, include_areas=True)
        target_map["set_thermostat"] = climate_targets
        # If there is a single climate entity exposed, allow omitting target
        unique_climate_eids = {s.entity_id for s, _, _ in climates}
        if len(unique_climate_eids) == 1:
            first_state = climates[0][0]
            default_label = _normalize_label(
                first_state.attributes.get("friendly_name") or first_state.entity_id
            )
            default_thermostat = TargetRef(
                label=default_label,
                entity_ids=(first_state.entity_id,),
                domains=(CLIMATE_DOMAIN,),
            )

        climate_props: dict[str, Any] = {
            "target": {
                "type": "string",
                "enum": list(climate_targets.keys()),
                "description": "Thermostat or room name.",
            },
            "temperature": {
                "type": "integer",
                "minimum": min_temp,
                "maximum": max_temp,
                "description": f"Target temperature in {temp_unit} ({min_temp} to {max_temp}).",
            },
            "mode": {
                "type": "string",
                "enum": ["heat", "cool", "auto", "off"],
                "description": "HVAC mode; include only when explicitly stated.",
            },
        }
        climate_required = ["temperature"] if default_thermostat is not None else ["target", "temperature"]
        tools.append(
            {
                "name": "set_thermostat",
                "description": (
                    f"Set thermostat target temperature in {temp_unit} and optionally HVAC mode. "
                    "Never use for fans or lights."
                ),
                "parameters": {
                    "type": "object",
                    "properties": climate_props,
                    "required": climate_required,
                },
            }
        )

    # 4. Covers / Blinds / Garage Doors
    if covers:
        cover_targets = _register_targets(covers, include_areas=True)
        target_map["control_covers"] = cover_targets
        tools.append(
            {
                "name": "control_covers",
                "description": "Open, close, stop, or set position of blinds, shades, curtains, or garage doors.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target": {
                            "type": "string",
                            "enum": list(cover_targets.keys()),
                            "description": "Exposed cover or room name.",
                        },
                        "action": {
                            "type": "string",
                            "enum": ["open", "close", "stop"],
                            "description": "Cover action.",
                        },
                        "position_percent": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 100,
                            "description": "Target open percentage 0 to 100; include only when stated.",
                        },
                    },
                    "required": ["target", "action"],
                },
            }
        )

    # 5. Scenes & Scripts
    if scenes_scripts:
        scene_targets = _register_targets(scenes_scripts, include_areas=False)
        target_map["activate_scene_or_script"] = scene_targets
        tools.append(
            {
                "name": "activate_scene_or_script",
                "description": "Activate a named Home Assistant scene or run a named script.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "enum": list(scene_targets.keys()),
                            "description": "Exact scene or script name.",
                        },
                    },
                    "required": ["name"],
                },
            }
        )

    # 6. State Queries
    if queryable:
        query_targets = _register_targets(queryable, include_areas=True)
        if len(query_targets) > MAX_STATE_TARGETS:
            # Prefer areas, thermostats, locks, covers, lights, and concise names
            priority_domains = {CLIMATE_DOMAIN, "lock", COVER_DOMAIN, LIGHT_DOMAIN}
            sorted_q = sorted(
                query_targets.items(),
                key=lambda kv: (
                    kv[1].area_id is None,
                    not bool(set(kv[1].domains) & priority_domains),
                    len(kv[0]),
                    kv[0].lower(),
                ),
            )[:MAX_STATE_TARGETS]
            query_targets = dict(sorted_q)
        target_map["get_device_state"] = query_targets
        tools.append(
            {
                "name": "get_device_state",
                "description": (
                    "Check the current state, reading, or value of an exposed sensor, light, "
                    "lock, cover, thermostat, switch, or room."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target": {
                            "type": "string",
                            "enum": list(query_targets.keys()),
                            "description": "Exposed device, sensor, or room to inspect.",
                        },
                        "aspect": {
                            "type": "string",
                            "enum": ["status", "temperature", "humidity", "brightness", "battery"],
                            "description": "Specific reading requested; omit for general status.",
                        },
                    },
                    "required": ["target"],
                },
            }
        )

    # 7. Wake-up Alarm (when wake_up_alarm integration or set_wake_up_alarm script is present)
    alarm_backend = _detect_alarm_backend(hass)
    if alarm_backend is not None:
        tools.append(
            {
                "name": "set_alarm",
                "description": (
                    "Set a wake-up alarm for a stated clock time (hour and optional minute/am/pm). "
                    "Omit minute unless a non-zero minute is explicitly stated. "
                    "Never use this for lights, timers, or other devices."
                ),
                "triggers": [
                    r"\b(set|add|create|schedule)\b.*\balarm\b",
                    r"\balarm\s+(?:for|at)\s+(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b",
                    r"\bwake me up\b",
                ],
                "parameters": {
                    "type": "object",
                    "properties": {
                        "hour": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 23,
                            "description": "Alarm hour (1 to 12 with am/pm, or 0 to 23 in 24-hour time).",
                        },
                        "minute": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 59,
                            "description": "Alarm minute (0 to 59); omit if on the hour.",
                        },
                        "meridiem": {
                            "type": "string",
                            "enum": ["am", "pm"],
                            "description": "Include am or pm when spoken.",
                        },
                        "day": {
                            "type": "string",
                            "enum": ["today", "tomorrow"],
                            "description": "Include only when the user says today or tomorrow.",
                        },
                    },
                    "required": ["hour"],
                },
            }
        )

    system_facts = f"{NEEDLE_SYSTEM_BASE} temperature_unit: {temp_unit}"
    payload_str = json.dumps({"tools": tools, "system": system_facts}, sort_keys=True)
    fingerprint = hashlib.sha256(payload_str.encode("utf-8")).hexdigest()

    return NeedleToolset(
        tools=tools,
        target_map=target_map,
        system_facts=system_facts,
        fingerprint=fingerprint,
        temp_unit=temp_unit,
        default_thermostat=default_thermostat,
        alarm_backend=alarm_backend,
    )


def _resolve_target(
    tool_name: str, raw_target: Any, toolset: NeedleToolset
) -> TargetRef | None:
    """Resolve a target label against the tool's strict target map."""
    if not isinstance(raw_target, str):
        return None
    mapping = toolset.target_map.get(tool_name, {})
    if raw_target in mapping:
        return mapping[raw_target]
    lowered = raw_target.strip().lower()
    for key, ref in mapping.items():
        if key.lower() == lowered:
            return ref
    return None


def validate_calls(
    function_calls: list[dict[str, Any]],
    toolset: NeedleToolset,
    user_text: str = "",
) -> tuple[list[ResolvedAction], str | None]:
    """Validate every Needle function call strictly before executing anything.

    Returns (resolved_actions, None) on success, or ([], reason) on any validation failure.
    """
    if not function_calls:
        return [], "empty_calls"

    resolved: list[ResolvedAction] = []
    min_temp, max_temp = (50, 90) if "F" in toolset.temp_unit else (10, 32)

    for call in function_calls:
        name = call.get("name")
        args = call.get("arguments")
        if not isinstance(name, str) or not isinstance(args, dict):
            return [], f"malformed_call:{name}"

        if name == "control_lights":
            target = _resolve_target(name, args.get("target"), toolset)
            action = args.get("action")
            if target is None or action not in ("on", "off", "dim"):
                return [], f"invalid_light_call:{args}"

            brightness = args.get("brightness_percent")
            color = args.get("color")
            if brightness is not None and (
                not isinstance(brightness, (int, float)) or not (0 <= int(brightness) <= 100)
            ):
                return [], f"invalid_brightness:{brightness}"
            if color is not None and color not in COLOR_MAP:
                return [], f"invalid_color:{color}"

            data: dict[str, Any] = {"entity_id": list(target.entity_ids)}
            if action == "off":
                svc = "turn_off"
                summary = f"Turned off {target.label}"
            else:
                svc = "turn_on"
                if brightness is not None:
                    data["brightness_pct"] = int(brightness)
                if color is not None:
                    data.update(COLOR_MAP[color])
                parts: list[str] = []
                if action == "dim" and brightness is not None:
                    parts.append(f"Dimmed {target.label} to {int(brightness)}%")
                elif action == "dim":
                    data["brightness_pct"] = 30
                    parts.append(f"Dimmed {target.label}")
                else:
                    parts.append(f"Turned on {target.label}")
                    if brightness is not None:
                        parts.append(f"at {int(brightness)}%")
                if color is not None:
                    parts.append(f"in {color}")
                summary = " ".join(parts)

            resolved.append(
                ResolvedAction(
                    tool_name=name,
                    arguments=args,
                    target=target,
                    kind="service",
                    service_calls=((LIGHT_DOMAIN, svc, data),),
                    summary_text=summary,
                )
            )

        elif name == "adjust_volume":
            target = _resolve_target(name, args.get("target"), toolset)
            action = args.get("action")
            raw_steps = args.get("steps")
            if target is None or action not in ("up", "down", "mute", "unmute"):
                return [], f"invalid_volume_call:{args}"

            mp_eids = tuple(eid for eid in target.entity_ids if eid.startswith("media_player."))
            if not mp_eids:
                return [], f"incompatible_volume_target:{target.domains}"

            if action in ("mute", "unmute"):
                if user_text:
                    lowered = user_text.lower()
                    if action == "unmute" and not re.search(r"\bunmute\b", lowered):
                        return [], "ungrounded_volume_action:unmute"
                    if action == "mute" and not re.search(r"\bmute\b", lowered):
                        return [], "ungrounded_volume_action:mute"
                is_muted = action == "mute"
                verb = "Muted" if is_muted else "Unmuted"
                resolved.append(
                    ResolvedAction(
                        tool_name=name,
                        arguments=args,
                        target=target,
                        kind="service",
                        service_calls=(
                            (
                                "media_player",
                                "volume_mute",
                                {"entity_id": list(mp_eids), "is_volume_muted": is_muted},
                            ),
                        ),
                        summary_text=f"{verb} {target.label}",
                    )
                )
                continue

            if user_text:
                lowered = user_text.lower()
                if action == "up" and not re.search(
                    r"\b(up|louder|raise|increase|higher|boost)\b", lowered
                ):
                    return [], "ungrounded_volume_action:up"
                if action == "down" and not re.search(
                    r"\b(down|quieter|softer|lower|decrease|reduce)\b", lowered
                ):
                    return [], "ungrounded_volume_action:down"

            if raw_steps is not None and (
                not isinstance(raw_steps, (int, float))
                or not (1 <= int(raw_steps) <= MAX_VOLUME_STEPS)
            ):
                return [], f"invalid_volume_steps:{raw_steps}"

            extracted_steps = _extract_volume_steps(user_text) if user_text else None
            if raw_steps is not None:
                steps = int(raw_steps)
                if steps > 1 and user_text:
                    lowered = user_text.lower()
                    word = _NUMBER_WORDS.get(steps, "")
                    digit_hit = bool(re.search(rf"\b{steps}\b", lowered))
                    word_hit = bool(word and re.search(rf"\b{re.escape(word)}\b", lowered))
                    if not (digit_hit or word_hit):
                        return [], f"ungrounded_volume_steps:{steps}"
            elif extracted_steps is not None:
                # Deterministically recover explicit spoken steps ("by 5", "five steps") if omitted
                steps = extracted_steps
            else:
                steps = 1

            summary = f"Turned {action} {target.label} volume"
            if steps > 1:
                summary += f" by {steps}"
            mp_target = TargetRef(
                label=target.label,
                entity_ids=mp_eids,
                domains=("media_player",),
                area_id=target.area_id,
            )
            resolved.append(
                ResolvedAction(
                    tool_name=name,
                    arguments={**args, "action": f"volume_{action}", "volume_steps": steps},
                    target=mp_target,
                    kind="volume_step",
                    summary_text=summary,
                )
            )

        elif name == "control_device":
            target = _resolve_target(name, args.get("target"), toolset)
            action = args.get("action")
            speed = args.get("speed_percent")
            if target is None or not isinstance(action, str):
                return [], f"invalid_device_call:{args}"
            if speed is not None and (not isinstance(speed, (int, float)) or not (0 <= int(speed) <= 100)):
                return [], f"invalid_speed:{speed}"

            svc_calls: list[tuple[str, str, dict[str, Any]]] = []
            # Group target entities by domain and verify action compatibility
            by_domain: dict[str, list[str]] = {}
            for eid in target.entity_ids:
                dom = eid.split(".", 1)[0]
                by_domain.setdefault(dom, []).append(eid)

            for dom, eids in by_domain.items():
                if dom in ("switch", "input_boolean") and action in ("on", "off"):
                    svc_calls.append((dom, f"turn_{action}", {"entity_id": eids}))
                elif dom == "fan" and action in ("on", "off"):
                    payload: dict[str, Any] = {"entity_id": eids}
                    if action == "on" and speed is not None:
                        payload["percentage"] = int(speed)
                    svc_calls.append((dom, f"turn_{action}", payload))
                elif dom == "lock" and action in ("lock", "unlock"):
                    svc_calls.append((dom, action, {"entity_id": eids}))
                elif dom == "media_player":
                    mp_map = {
                        "on": ("turn_on", {"entity_id": eids}),
                        "off": ("turn_off", {"entity_id": eids}),
                        "play": ("media_play", {"entity_id": eids}),
                        "pause": ("media_pause", {"entity_id": eids}),
                        "stop": ("media_stop", {"entity_id": eids}),
                        "mute": ("volume_mute", {"entity_id": eids, "is_volume_muted": True}),
                        "unmute": ("volume_mute", {"entity_id": eids, "is_volume_muted": False}),
                    }
                    if action in mp_map:
                        svc, payload = mp_map[action]
                        svc_calls.append((dom, svc, payload))

            if not svc_calls:
                return [], f"incompatible_device_action:{action}:{target.domains}"

            verb_map = {
                "on": "Turned on",
                "off": "Turned off",
                "lock": "Locked",
                "unlock": "Unlocked",
                "play": "Resumed",
                "pause": "Paused",
                "stop": "Stopped",
                "mute": "Muted",
                "unmute": "Unmuted",
            }
            summary = f"{verb_map.get(action, action.capitalize())} {target.label}"
            if speed is not None and action == "on":
                summary += f" at {int(speed)}%"

            resolved.append(
                ResolvedAction(
                    tool_name=name,
                    arguments=args,
                    target=target,
                    kind="service",
                    service_calls=tuple(svc_calls),
                    summary_text=summary,
                )
            )

        elif name == "set_thermostat":
            raw_target = args.get("target")
            if raw_target is None and toolset.default_thermostat is not None:
                target = toolset.default_thermostat
            else:
                target = _resolve_target(name, raw_target, toolset)

            temp = args.get("temperature")
            mode = args.get("mode")
            if target is None or not isinstance(temp, (int, float)):
                return [], f"invalid_thermostat_call:{args}"
            temp_val = round(temp)
            if not (min_temp <= temp_val <= max_temp):
                return [], f"temperature_out_of_range:{temp_val}"
            if mode is not None and mode not in ("heat", "cool", "auto", "off"):
                return [], f"invalid_hvac_mode:{mode}"

            payload = {"entity_id": list(target.entity_ids), "temperature": temp_val}
            if mode is not None:
                payload["hvac_mode"] = mode
            summary = f"Set {target.label} to {temp_val}{toolset.temp_unit}"
            if mode is not None:
                summary += f" ({mode})"

            resolved.append(
                ResolvedAction(
                    tool_name=name,
                    arguments=args,
                    target=target,
                    kind="service",
                    service_calls=((CLIMATE_DOMAIN, "set_temperature", payload),),
                    summary_text=summary,
                )
            )

        elif name == "control_covers":
            target = _resolve_target(name, args.get("target"), toolset)
            action = args.get("action")
            pos = args.get("position_percent")
            if target is None or action not in ("open", "close", "stop"):
                return [], f"invalid_cover_call:{args}"
            if pos is not None and (not isinstance(pos, (int, float)) or not (0 <= int(pos) <= 100)):
                return [], f"invalid_position:{pos}"

            if pos is not None:
                svc = "set_cover_position"
                payload = {"entity_id": list(target.entity_ids), "position": int(pos)}
                summary = f"Set {target.label} to {int(pos)}%"
            else:
                svc_map = {
                    "open": ("open_cover", "Opened"),
                    "close": ("close_cover", "Closed"),
                    "stop": ("stop_cover", "Stopped"),
                }
                svc, verb = svc_map[action]
                payload = {"entity_id": list(target.entity_ids)}
                summary = f"{verb} {target.label}"

            resolved.append(
                ResolvedAction(
                    tool_name=name,
                    arguments=args,
                    target=target,
                    kind="service",
                    service_calls=((COVER_DOMAIN, svc, payload),),
                    summary_text=summary,
                )
            )

        elif name == "activate_scene_or_script":
            target = _resolve_target(name, args.get("name"), toolset)
            if target is None:
                return [], f"invalid_scene_or_script:{args}"
            calls: list[tuple[str, str, dict[str, Any]]] = []
            for eid in target.entity_ids:
                dom = eid.split(".", 1)[0]
                if dom in ("scene", "script"):
                    calls.append((dom, "turn_on", {"entity_id": eid}))
            if not calls:
                return [], f"no_scene_or_script_entities:{target}"
            resolved.append(
                ResolvedAction(
                    tool_name=name,
                    arguments=args,
                    target=target,
                    kind="service",
                    service_calls=tuple(calls),
                    summary_text=f"Activated {target.label}",
                )
            )

        elif name == "get_device_state":
            target = _resolve_target(name, args.get("target"), toolset)
            aspect = args.get("aspect")
            if target is None:
                return [], f"invalid_state_query:{args}"
            if aspect is not None and aspect not in (
                "status",
                "temperature",
                "humidity",
                "brightness",
                "battery",
            ):
                return [], f"invalid_aspect:{aspect}"
            resolved.append(
                ResolvedAction(
                    tool_name=name,
                    arguments=args,
                    target=target,
                    kind="state_query",
                )
            )

        elif name == "set_alarm":
            if toolset.alarm_backend is None:
                return [], "alarm_backend_unavailable"
            norm_text = normalize_spoken_times(user_text) if user_text else ""
            # Multi-action / query / cancellation alarm commands belong in Stage 3
            if norm_text and re.search(
                r"\b(cancel|delete|remove|clear|change|move|stop|dismiss|snooze|turn\s+off|is\s+there|do\s+i\s+have|when(?:'s|\s+is)|what\s+alarms?)\b",
                norm_text,
                re.IGNORECASE,
            ):
                return [], "compound_alarm_request"

            raw_hour = args.get("hour")
            raw_minute = args.get("minute")
            meridiem = args.get("meridiem")
            day = args.get("day")

            if not isinstance(raw_hour, (int, float)) or not (0 <= int(raw_hour) <= 23):
                return [], f"invalid_alarm_hour:{raw_hour}"
            if raw_minute is not None and (
                not isinstance(raw_minute, (int, float)) or not (0 <= int(raw_minute) <= 59)
            ):
                return [], f"invalid_alarm_minute:{raw_minute}"
            if meridiem is not None and meridiem not in ("am", "pm"):
                return [], f"invalid_alarm_meridiem:{meridiem}"
            if day is not None and day not in ("today", "tomorrow"):
                return [], f"invalid_alarm_day:{day}"

            hour = int(raw_hour)
            minute = int(raw_minute) if raw_minute is not None else 0

            # Recover explicit H:MM minutes deterministically so "4:50 am" never drops to "4:00 am"
            explicit_hm = _extract_explicit_clock_time(norm_text) if norm_text else None
            if explicit_hm is not None:
                exp_h, exp_m, exp_mer = explicit_hm
                hour_12_val = hour % 12 or 12
                if exp_h in (hour, hour_12_val):
                    if raw_minute is None or minute == 0:
                        minute = exp_m
                    elif minute != exp_m:
                        return [], f"alarm_minute_mismatch:{minute}!={exp_m}"
                    if meridiem is None and exp_mer is not None:
                        meridiem = exp_mer

            # Verify the alarm hour and minute are grounded in the normalized utterance
            if norm_text:
                lowered_norm = norm_text.lower()
                hour_12_check = hour % 12 or 12
                candidates = {str(hour), f"{hour:02d}", str(hour_12_check)}
                if hour_word := _NUMBER_WORDS.get(hour_12_check):
                    candidates.add(hour_word)
                if not any(
                    re.search(rf"\b{re.escape(c)}(?::\d{{2}})?(?:\s*[ap]\.?m\.?)?\b", lowered_norm)
                    for c in candidates
                ):
                    return [], f"ungrounded_alarm_hour:{hour}"
                if minute != 0 and not re.search(rf"(?::|\b)0?{minute}\b", lowered_norm):
                    return [], f"ungrounded_alarm_minute:{minute}"

            # Infer am/pm from single-token forms like "7am", "7:30pm", "7 a.m." when omitted
            if meridiem is None and norm_text:
                lowered_text = norm_text.lower()
                if re.search(r"\b\d{1,2}(?::\d{2})?\s*p\.?m\.?\b", lowered_text):
                    meridiem = "pm"
                elif re.search(r"\b\d{1,2}(?::\d{2})?\s*a\.?m\.?\b", lowered_text):
                    meridiem = "am"
            if day is None and norm_text:
                lowered_text = norm_text.lower()
                if re.search(r"\btomorrow\b", lowered_text):
                    day = "tomorrow"
                elif re.search(r"\btoday\b", lowered_text):
                    day = "today"
            if meridiem == "pm" and 1 <= hour <= 11:
                hour += 12
            elif meridiem == "am" and hour == 12:
                hour = 0

            now = dt_util.now()
            target_dt: datetime = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            if day == "tomorrow":
                target_dt = target_dt + timedelta(days=1)
            elif target_dt <= now:
                # If requested time already passed today, roll to tomorrow unless user explicitly said today
                if day == "today":
                    return [], "alarm_time_in_past"
                target_dt = target_dt + timedelta(days=1)

            formatted_dt = target_dt.strftime("%Y-%m-%d %H:%M:%S")
            day_label = "today" if target_dt.date() == now.date() else "tomorrow"
            hour_12 = target_dt.hour % 12 or 12
            ampm = "AM" if target_dt.hour < 12 else "PM"
            spoken_time = f"{hour_12}:{target_dt.minute:02d} {ampm}"

            svc_call = (
                "wake_up_alarm",
                "add_alarm",
                {"datetime": formatted_dt},
            )

            resolved.append(
                ResolvedAction(
                    tool_name=name,
                    arguments=args,
                    target=None,
                    kind="service",
                    service_calls=(svc_call,),
                    summary_text=f"Alarm set for {spoken_time} {day_label}",
                )
            )

        else:
            return [], f"unknown_tool:{name}"

    return resolved, None


def _format_state_query(
    hass: HomeAssistant,
    target: TargetRef,
    aspect: str | None,
) -> str:
    """Format a natural spoken answer for a Needle state query."""
    states = [s for eid in target.entity_ids if (s := hass.states.get(eid)) is not None]
    if not states:
        return f"I couldn't find a current state for {target.label}."

    # If the user asked for a specific aspect on an area/group, prioritize matching sensors/attributes
    if aspect and aspect != "status":
        matched: list[str] = []
        for st in states:
            fname = _normalize_label(st.attributes.get("friendly_name") or st.entity_id)
            dev_class = str(st.attributes.get("device_class") or "").lower()
            unit = st.attributes.get("unit_of_measurement") or ""

            if aspect == "temperature":
                if dev_class == "temperature":
                    matched.append(f"{fname} is {st.state}{unit}")
                elif "current_temperature" in st.attributes:
                    matched.append(
                        f"{fname} is {st.attributes['current_temperature']}"
                        f"{st.attributes.get('temperature_unit', '')}"
                    )
            elif aspect == "humidity":
                if dev_class == "humidity":
                    matched.append(f"{fname} is {st.state}{unit}")
                elif "current_humidity" in st.attributes:
                    matched.append(f"{fname} humidity is {st.attributes['current_humidity']}%")
            elif aspect == "brightness" and st.domain == LIGHT_DOMAIN:
                bri = st.attributes.get("brightness")
                if bri is not None:
                    pct = round(int(bri) * 100 / 255)
                    matched.append(f"{fname} is at {pct}% brightness")
                else:
                    matched.append(f"{fname} is {st.state}")
            elif aspect == "battery" and dev_class == "battery":
                matched.append(f"{fname} is at {st.state}{unit or '%'}")

        if matched:
            return ", ".join(matched) + "."

    # General status formatting
    parts: list[str] = []
    for st in states[:5]:
        fname = _normalize_label(st.attributes.get("friendly_name") or st.entity_id)
        unit = st.attributes.get("unit_of_measurement") or ""
        if st.domain == CLIMATE_DOMAIN and "current_temperature" in st.attributes:
            parts.append(
                f"{fname} is {st.state} at {st.attributes['current_temperature']}"
                f"{st.attributes.get('temperature_unit', '')}"
            )
        elif st.domain == LIGHT_DOMAIN and st.state == "on" and st.attributes.get("brightness") is not None:
            pct = round(int(st.attributes["brightness"]) * 100 / 255)
            parts.append(f"{fname} is on at {pct}%")
        elif unit:
            parts.append(f"{fname} is {st.state}{unit}")
        else:
            parts.append(f"{fname} is {st.state}")

    if len(states) > 5:
        parts.append(f"and {len(states) - 5} more")

    return ", ".join(parts) + "."


async def async_execute_actions(
    hass: HomeAssistant,
    actions: list[ResolvedAction],
    context: Context | None = None,
) -> str:
    """Execute validated Needle actions in Home Assistant and return spoken reply text."""
    responses: list[str] = []

    for action in actions:
        if action.kind == "state_query" and action.target is not None:
            responses.append(
                _format_state_query(hass, action.target, action.arguments.get("aspect"))
            )
            continue

        if action.kind == "volume_step" and action.target is not None:
            mp_action = str(action.arguments.get("action") or "volume_down")
            steps = max(1, min(MAX_VOLUME_STEPS, int(action.arguments.get("volume_steps", 1))))
            direction = 1 if mp_action == "volume_up" else -1
            executed_any = False

            for eid in action.target.entity_ids:
                st = hass.states.get(eid)
                features = int(st.attributes.get("supported_features", 0)) if st else 0

                if (features & MEDIA_FEATURE_VOLUME_STEP) or features == 0:
                    for step_idx in range(steps):
                        await hass.services.async_call(
                            "media_player",
                            mp_action,
                            {"entity_id": eid},
                            blocking=True,
                            context=context,
                        )
                        if step_idx + 1 < steps:
                            await asyncio.sleep(0.18)
                    executed_any = True
                elif features & MEDIA_FEATURE_VOLUME_SET:
                    current_vol = st.attributes.get("volume_level") if st else None
                    base_vol = float(current_vol) if isinstance(current_vol, (int, float)) else 0.5
                    new_vol = max(0.0, min(1.0, round(base_vol + direction * steps * 0.05, 2)))
                    await hass.services.async_call(
                        "media_player",
                        "volume_set",
                        {"entity_id": eid, "volume_level": new_vol},
                        blocking=True,
                        context=context,
                    )
                    executed_any = True

            if not executed_any:
                raise RuntimeError(
                    f"No target media_player on {action.target.label} supports volume control"
                )
            if action.summary_text:
                responses.append(action.summary_text)
            continue

        for domain, service, service_data in action.service_calls:
            _LOGGER.debug(
                "Needle executing HA service %s.%s with %s", domain, service, service_data
            )
            await hass.services.async_call(
                domain,
                service,
                service_data,
                blocking=True,
                context=context,
            )

        if action.summary_text:
            responses.append(action.summary_text)

    if not responses:
        return "Done."
    if len(responses) == 1:
        text = responses[0]
        return text if text.endswith(".") else f"{text}."

    # Combine multiple responses gracefully
    cleaned = [r.rstrip(".") for r in responses]
    return "; ".join(cleaned) + "."
