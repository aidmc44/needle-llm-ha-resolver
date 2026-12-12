"""Tests for dynamic Needle 3 toolset generation, validation, and execution."""

from __future__ import annotations

import pytest

from custom_components.needle_llm_agent.needle_tools import (
    async_execute_actions,
    build_needle_toolset,
    validate_calls,
)
from tests.conftest import FakeHass


def test_toolset_excludes_unexposed_entities(sample_hass: FakeHass) -> None:
    toolset = build_needle_toolset(sample_hass)
    tool_names = {t["name"] for t in toolset.tools}

    assert tool_names == {
        "control_lights",
        "control_device",
        "set_thermostat",
        "control_covers",
        "activate_scene_or_script",
        "get_device_state",
    }

    light_enum = toolset.target_map["control_lights"].keys()
    assert "Kitchen" in light_enum
    assert "Kitchen Ceiling" in light_enum
    assert "Living Room" in light_enum
    assert "Secret Closet Light" not in light_enum


def test_toolset_prunes_missing_domains_and_uses_celsius() -> None:
    from homeassistant.core import State

    hass = FakeHass(
        states=[
            State("climate.office", "heat", {"friendly_name": "Office Thermostat"}),
        ],
        exposed={"climate.office"},
        temp_unit="°C",
    )
    toolset = build_needle_toolset(hass)
    names = [t["name"] for t in toolset.tools]
    assert names == ["set_thermostat", "get_device_state"]

    thermo = toolset.tools[0]
    temp_prop = thermo["parameters"]["properties"]["temperature"]
    assert temp_prop["minimum"] == 10
    assert temp_prop["maximum"] == 32
    # Single exposed thermostat makes `target` optional
    assert thermo["parameters"]["required"] == ["temperature"]
    assert toolset.default_thermostat is not None


def test_validate_and_execute_light_and_thermostat_parallel(sample_hass: FakeHass) -> None:
    toolset = build_needle_toolset(sample_hass)
    calls = [
        {
            "name": "control_lights",
            "arguments": {
                "target": "Living Room",
                "action": "dim",
                "brightness_percent": 35,
                "color": "warm white",
            },
        },
        {
            "name": "set_thermostat",
            "arguments": {"temperature": 70, "mode": "heat"},
        },
    ]

    actions, err = validate_calls(calls, toolset)
    assert err is None
    assert len(actions) == 2

    # Execute against fake HA
    import asyncio

    reply = asyncio.run(async_execute_actions(sample_hass, actions))
    assert "Dimmed Living Room to 35% in warm white" in reply
    assert "Set Main Thermostat to 70°F (heat)" in reply

    assert sample_hass.services.async_call.await_count == 2
    first_call = sample_hass.services.async_call.await_args_list[0]
    assert first_call.args[0] == "light"
    assert first_call.args[1] == "turn_on"
    assert first_call.args[2]["brightness_pct"] == 35
    assert first_call.args[2]["color_temp_kelvin"] == 2700


def test_validate_rejects_hallucinated_target_and_incompatible_domain(
    sample_hass: FakeHass,
) -> None:
    toolset = build_needle_toolset(sample_hass)

    # Hallucinated unexposed entity
    actions, err = validate_calls(
        [{"name": "control_lights", "arguments": {"target": "Secret Closet Light", "action": "on"}}],
        toolset,
    )
    assert actions == []
    assert err is not None and "invalid_light_call" in err

    # Incompatible action: trying to "lock" a switch
    actions, err = validate_calls(
        [{"name": "control_device", "arguments": {"target": "Coffee Maker", "action": "lock"}}],
        toolset,
    )
    assert actions == []
    assert err is not None and "incompatible_device_action" in err

    # Out-of-bounds temperature (Fahrenheit bounds are 50..90)
    actions, err = validate_calls(
        [{"name": "set_thermostat", "arguments": {"temperature": 120}}],
        toolset,
    )
    assert actions == []
    assert err is not None and "temperature_out_of_range" in err


@pytest.mark.asyncio
async def test_state_query_formatting_temperature_and_status(sample_hass: FakeHass) -> None:
    toolset = build_needle_toolset(sample_hass)

    actions, err = validate_calls(
        [{"name": "get_device_state", "arguments": {"target": "Living Room", "aspect": "temperature"}}],
        toolset,
    )
    assert err is None
    reply = await async_execute_actions(sample_hass, actions)
    assert "Living Room Temperature is 71°F" in reply

    actions2, err2 = validate_calls(
        [{"name": "get_device_state", "arguments": {"target": "Front Door"}}],
        toolset,
    )
    assert err2 is None
    reply2 = await async_execute_actions(sample_hass, actions2)
    assert "Front Door is locked" in reply2


def test_parameterized_scripts_excluded_from_needle() -> None:
    from homeassistant.core import State

    hass = FakeHass(
        states=[
            State("script.goodnight", "off", {"friendly_name": "Goodnight"}),
            State(
                "script.set_wake_up_alarm",
                "off",
                {"friendly_name": "Set wake-up alarm", "fields": {"alarm_datetime": {}}},
            ),
        ],
        exposed={"script.goodnight", "script.set_wake_up_alarm"},
    )
    toolset = build_needle_toolset(hass)
    scene_targets = toolset.target_map["activate_scene_or_script"]
    assert "Goodnight" in scene_targets
    assert "Set wake-up alarm" not in scene_targets


@pytest.mark.asyncio
async def test_set_alarm_tool_resolves_local_date_and_calls_script(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import UTC, datetime

    from homeassistant.core import State
    from homeassistant.util import dt as dt_util

    # Fixed local time: 2026-12-03 01:30
    monkeypatch.setattr(dt_util, "now", lambda: datetime(2026, 12, 3, 1, 30, 0, tzinfo=UTC))

    hass = FakeHass(
        states=[
            State(
                "script.set_wake_up_alarm",
                "off",
                {"friendly_name": "Set wake-up alarm", "fields": {"alarm_datetime": {}}},
            ),
        ],
        exposed={"script.set_wake_up_alarm"},
    )
    toolset = build_needle_toolset(hass)
    assert any(t["name"] == "set_alarm" for t in toolset.tools)

    # 7am at 1:30 AM -> today 2026-12-03 07:00:00
    actions, err = validate_calls(
        [{"name": "set_alarm", "arguments": {"hour": 7}}],
        toolset,
        user_text="set an alarm for 7am",
    )
    assert err is None
    reply = await async_execute_actions(hass, actions)
    assert reply == "Alarm set for 7:00 AM today."
    call = hass.services.async_call.await_args
    assert call.args[0] == "wake_up_alarm"
    assert call.args[1] == "add_alarm"
    assert call.args[2] == {"datetime": "2026-12-03 07:00:00"}

    # 6:30 pm converted by Needle to 24h hour=18, minute=30 -> grounded against "6:30 pm"!
    actions_pm, err_pm = validate_calls(
        [{"name": "set_alarm", "arguments": {"hour": 18, "minute": 30}}],
        toolset,
        user_text="set an alarm for 6:30 pm",
    )
    assert err_pm is None
    assert actions_pm[0].service_calls[0][2] == {"datetime": "2026-12-03 18:30:00"}
    assert actions_pm[0].summary_text == "Alarm set for 6:30 PM today"

    # Hallucinated hour not in user_text -> rejected!
    bad_actions, bad_err = validate_calls(
        [{"name": "set_alarm", "arguments": {"hour": 7}}],
        toolset,
        user_text="set an alarm",
    )
    assert bad_actions == []
    assert bad_err is not None and "ungrounded_alarm_hour" in bad_err

    # 1am at 1:30 AM (no day specified) -> rolls automatically to tomorrow 2026-12-04 01:00:00
    actions2, err2 = validate_calls(
        [{"name": "set_alarm", "arguments": {"hour": 1, "meridiem": "am"}}],
        toolset,
        user_text="set an alarm for 1am",
    )
    assert err2 is None
    assert actions2[0].service_calls[0][2] == {"datetime": "2026-12-04 01:00:00"}
    assert "tomorrow" in actions2[0].summary_text


def test_transient_unavailable_state_does_not_bust_toolset_fingerprint() -> None:
    from homeassistant.core import State

    hass_online = FakeHass(
        states=[State("light.kitchen_main", "on", {"friendly_name": "Kitchen Ceiling"})],
        exposed={"light.kitchen_main"},
    )
    hass_offline = FakeHass(
        states=[State("light.kitchen_main", "unavailable", {"friendly_name": "Kitchen Ceiling"})],
        exposed={"light.kitchen_main"},
    )
    ts_online = build_needle_toolset(hass_online)
    ts_offline = build_needle_toolset(hass_offline)
    assert ts_online.fingerprint == ts_offline.fingerprint
    assert "Kitchen Ceiling" in ts_offline.target_map["control_lights"]


@pytest.mark.asyncio
async def test_universal_tv_and_speaker_volume_step_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from homeassistant.core import State

    # Avoid real sleep in unit tests
    async def _fast_sleep(_sec: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", _fast_sleep)

    hass = FakeHass(
        states=[
            # Roku-style TV: supports VOLUME_STEP (1024), NOT VOLUME_SET (4)
            State(
                "media_player.living_room_magic_mirror",
                "on",
                {"friendly_name": "Magic Mirror", "supported_features": 151481},
            ),
            # Speaker that only supports VOLUME_SET (4), NOT VOLUME_STEP (1024)
            State(
                "media_player.patio_speaker",
                "playing",
                {"friendly_name": "Patio Speaker", "supported_features": 4, "volume_level": 0.6},
            ),
        ],
        exposed={"media_player.living_room_magic_mirror", "media_player.patio_speaker"},
    )
    toolset = build_needle_toolset(hass)
    assert any(t["name"] == "adjust_volume" for t in toolset.tools)

    # 1. Roku TV volume down by 5 (spoken word "five" grounded cleanly)
    actions, err = validate_calls(
        [
            {
                "name": "adjust_volume",
                "arguments": {
                    "target": "Magic Mirror",
                    "action": "down",
                    "steps": 5,
                },
            }
        ],
        toolset,
        user_text="turn the volume down on magic mirror by five",
    )
    assert err is None
    reply = await async_execute_actions(hass, actions)
    assert reply == "Turned down Magic Mirror volume by 5."
    assert hass.services.async_call.await_count == 5
    for call in hass.services.async_call.await_args_list:
        assert call.args[0] == "media_player"
        assert call.args[1] == "volume_down"
        assert call.args[2] == {"entity_id": "media_player.living_room_magic_mirror"}

    # 1b. If Needle omits `steps`, validate_calls extracts "by 4" from user_text deterministically
    hass.services.async_call.reset_mock()
    actions_auto, err_auto = validate_calls(
        [
            {
                "name": "adjust_volume",
                "arguments": {"target": "Magic Mirror", "action": "up"},
            }
        ],
        toolset,
        user_text="Turn the volume up on Magic Mirror by 4.",
    )
    assert err_auto is None
    reply_auto = await async_execute_actions(hass, actions_auto)
    assert reply_auto == "Turned up Magic Mirror volume by 4."
    assert hass.services.async_call.await_count == 4

    # 2. VOLUME_SET-only speaker falls back to volume_set cleanly (+2 steps = +0.10)
    hass.services.async_call.reset_mock()
    actions2, err2 = validate_calls(
        [
            {
                "name": "adjust_volume",
                "arguments": {
                    "target": "Patio Speaker",
                    "action": "up",
                    "steps": 2,
                },
            }
        ],
        toolset,
        user_text="turn up Patio Speaker volume by 2",
    )
    assert err2 is None
    reply2 = await async_execute_actions(hass, actions2)
    assert reply2 == "Turned up Patio Speaker volume by 2."
    assert hass.services.async_call.await_count == 1
    call2 = hass.services.async_call.await_args
    assert call2.args[0] == "media_player"
    assert call2.args[1] == "volume_set"
    assert call2.args[2] == {"entity_id": "media_player.patio_speaker", "volume_level": 0.7}

    # 3. Ungrounded hallucinated step count is rejected
    bad_actions, bad_err = validate_calls(
        [
            {
                "name": "adjust_volume",
                "arguments": {
                    "target": "Magic Mirror",
                    "action": "down",
                    "steps": 12,
                },
            }
        ],
        toolset,
        user_text="turn down magic mirror volume",
    )
    assert bad_actions == []
    assert bad_err is not None and "ungrounded_volume_steps" in bad_err


@pytest.mark.asyncio
async def test_normalize_spoken_times_and_alarm_minute_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import UTC, datetime

    from homeassistant.core import State
    from homeassistant.util import dt as dt_util

    from custom_components.needle_llm_agent.needle_tools import normalize_spoken_times

    assert normalize_spoken_times("Set an alarm for 4.50am") == "Set an alarm for 4:50 am"
    assert (
        normalize_spoken_times("Cancel the 4.30 a.m. alarm and set an alarm for 4.50 a.m.")
        == "Cancel the 4:30 am alarm and set an alarm for 4:50 am"
    )
    assert normalize_spoken_times("Set the alarm for 4 colon 50 a.m.") == "Set the alarm for 4:50 am"
    assert normalize_spoken_times("Cancel the 430 alarm.") == "Cancel the 4:30 alarm."
    assert normalize_spoken_times("Set an alarm for half past 4 am") == "Set an alarm for 4:30 am"
    assert normalize_spoken_times("Set an alarm for four fifty am") == "Set an alarm for 4:50 am"
    assert normalize_spoken_times("Set an alarm for quarter to five") == "Set an alarm for 4:45"
    # Non-time decimals must not be corrupted
    assert normalize_spoken_times("Temperature is 64.76 degrees") == "Temperature is 64.76 degrees"

    # Fixed local time: 2026-12-05 23:20 -> 4:50 AM is tomorrow (2026-12-06 04:50:00)
    monkeypatch.setattr(dt_util, "now", lambda: datetime(2026, 12, 5, 23, 20, 0, tzinfo=UTC))
    hass = FakeHass(
        states=[State("sensor.next_alarm", "unknown", {"friendly_name": "Next alarm"})],
        exposed={"sensor.next_alarm"},
    )
    toolset = build_needle_toolset(hass)

    # Even if Needle omits `minute` on "4.50am", validate_calls recovers :50 deterministically
    actions, err = validate_calls(
        [{"name": "set_alarm", "arguments": {"hour": 4, "meridiem": "am"}}],
        toolset,
        user_text="Set an alarm for 4.50am",
    )
    assert err is None
    assert actions[0].service_calls[0][2] == {"datetime": "2026-12-06 04:50:00"}
    assert actions[0].summary_text == "Alarm set for 4:50 AM tomorrow"

    # Compound cancel + set alarm escalates cleanly to Stage 3
    comp_actions, comp_err = validate_calls(
        [{"name": "set_alarm", "arguments": {"hour": 4, "minute": 50, "meridiem": "am"}}],
        toolset,
        user_text="Cancel the 4.30 a.m. alarm and set an alarm for 4.50 a.m.",
    )
    assert comp_actions == []
    assert comp_err == "compound_alarm_request"


def test_off_topic_fastpath_skips_general_knowledge_but_keeps_home_commands(
    sample_hass: FakeHass,
) -> None:
    from custom_components.needle_llm_agent.needle_tools import is_obvious_non_home_query

    toolset = build_needle_toolset(sample_hass)

    # Purely off-topic / non-Needle requests skip Needle straight to Stage 3
    assert is_obvious_non_home_query(toolset, "Why is snow white?") is True
    assert is_obvious_non_home_query(toolset, "Who won the World Series in 2024?") is True
    assert is_obvious_non_home_query(toolset, "What is the weather forecast tomorrow?") is True
    assert is_obvious_non_home_query(toolset, "Tell me a joke") is True
    assert is_obvious_non_home_query(toolset, "Cancel the 4:30 am alarm") is True
    assert is_obvious_non_home_query(toolset, "What alarms do I have set?") is True

    # Any home entity, area, or home-control keyword still goes through Needle
    assert is_obvious_non_home_query(toolset, "What is the status of Kitchen Ceiling?") is False
    assert is_obvious_non_home_query(toolset, "Why is the living room light on?") is False
    assert is_obvious_non_home_query(toolset, "Set an alarm for 4:50 am") is False
    assert is_obvious_non_home_query(toolset, "Turn the volume up on Magic Mirror by 4") is False
    assert is_obvious_non_home_query(toolset, "What is the temperature in Living Room?") is False
    assert is_obvious_non_home_query(toolset, "It's freezing in here") is False


def test_clipped_alarm_trigger_and_question_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import UTC, datetime

    from homeassistant.core import State
    from homeassistant.util import dt as dt_util

    from custom_components.needle_llm_agent.needle_tools import (
        is_obvious_non_home_query,
        toolset_matches_trigger,
    )

    # Late night (11:43 PM): "alarm for 7" should trigger set_alarm and roll to tomorrow 7:00 AM
    monkeypatch.setattr(dt_util, "now", lambda: datetime(2026, 12, 8, 23, 43, 0, tzinfo=UTC))
    hass = FakeHass(
        states=[State("sensor.next_alarm", "unknown", {"friendly_name": "Next alarm"})],
        exposed={"sensor.next_alarm"},
    )
    toolset = build_needle_toolset(hass)

    # Clipped Whisper phrases trigger set_alarm and are NOT bypassed as off-topic
    for phrase in (
        "So, a little alarm for 7.",
        "It's an alarm for 7 a.m.",
        "alarm at 6:30",
        "an alarm for seven",
    ):
        assert toolset_matches_trigger(toolset, phrase) is True
        assert is_obvious_non_home_query(toolset, phrase) is False

    # Questions/cancellations about alarms STILL bypass Needle straight to Stage 3
    for non_set in (
        "Is there an alarm for 7?",
        "Do I have an alarm for 7 a.m.?",
        "Cancel the alarm for 7",
        "When is my next alarm?",
    ):
        assert is_obvious_non_home_query(toolset, non_set) is True

    actions, err = validate_calls(
        [{"name": "set_alarm", "arguments": {"hour": 7}}],
        toolset,
        user_text="So, a little alarm for 7.",
    )
    assert err is None
    assert actions[0].service_calls[0][2] == {"datetime": "2026-12-09 07:00:00"}
    assert actions[0].summary_text == "Alarm set for 7:00 AM tomorrow"

    # Spoken word hour ("seven") is grounded too
    actions_word, err_word = validate_calls(
        [{"name": "set_alarm", "arguments": {"hour": 7}}],
        toolset,
        user_text="an alarm for seven",
    )
    assert err_word is None
    assert actions_word[0].service_calls[0][2] == {"datetime": "2026-12-09 07:00:00"}


def test_deterministic_alarm_query_fastpath(monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import UTC, datetime

    from homeassistant.core import State
    from homeassistant.util import dt as dt_util

    from custom_components.needle_llm_agent.needle_tools import try_handle_alarm_query

    monkeypatch.setattr(dt_util, "now", lambda: datetime(2026, 12, 12, 0, 5, 0, tzinfo=UTC))
    monkeypatch.setattr(dt_util, "as_local", lambda d: d, raising=False)
    monkeypatch.setattr(
        dt_util,
        "parse_datetime",
        datetime.fromisoformat,
        raising=False,
    )

    # 1. Single active alarm today
    hass_one = FakeHass(
        states=[
            State(
                "sensor.next_alarm",
                "2026-12-12T07:00:00+00:00",
                {"alarm_times": ["2026-12-12T07:00:00+00:00"], "alarms_count": 1},
            )
        ]
    )
    assert try_handle_alarm_query(hass_one, "When's my alarm set for?") == "Your alarm is set for 7:00 AM today."
    assert try_handle_alarm_query(hass_one, "What time is my alarm for?") == "Your alarm is set for 7:00 AM today."
    assert try_handle_alarm_query(hass_one, "Is there an alarm for 7?") == "Yes, you have an alarm set for 7:00 AM today."
    assert try_handle_alarm_query(hass_one, "Do I have an alarm for 8?") == (
        "No, you don't have an alarm for that time. Your next alarm is set for 7:00 AM today."
    )

    # 2. No active alarms
    hass_none = FakeHass(
        states=[State("sensor.next_alarm", "unknown", {"alarm_times": [], "alarms_count": 0})]
    )
    assert try_handle_alarm_query(hass_none, "What time is my alarm for?") == "You have no active alarms set."
    assert try_handle_alarm_query(hass_none, "Do I have any alarms?") == "No, you have no active alarms set."

    # 3. Multiple active alarms
    hass_multi = FakeHass(
        states=[
            State(
                "sensor.next_alarm",
                "2026-12-12T07:00:00+00:00",
                {
                    "alarm_times": [
                        "2026-12-12T07:00:00+00:00",
                        "2026-12-13T08:30:00+00:00",
                    ],
                    "alarms_count": 2,
                },
            )
        ]
    )
    assert try_handle_alarm_query(hass_multi, "What alarms do I have set?") == (
        "You have 2 alarms set: 7:00 AM today and 8:30 AM tomorrow."
    )

    # 4. Never intercepts mutations or non-alarm queries
    for non_query in (
        "Set an alarm for 7 am",
        "Cancel the alarm for 7",
        "Stop the alarm",
        "Why is snow white?",
        "Turn off the lamp",
    ):
        assert try_handle_alarm_query(hass_one, non_query) is None




