"""Tests for the transcript lines and level meters of the terminal interface."""

import unittest

from voice_agent.meter import LevelMeter
from voice_agent.transcript import (_OUTCOMES, FLOOR_DB, METER_WIDTH,
                                    audio_change_text, recorded_by,
                                    audio_text,
                                    elapsed_text, event_text, log_text,
                                    meter_text, take_over_is_asked)
from voice_agent.validation import document


class LevelMeterTest(unittest.TestCase):
    """The meter keeps the loudest sample of each side until a read."""

    def test_read_returns_the_loudest_sample_then_starts_again(self) -> None:
        meter = LevelMeter()
        meter.update(0.2, None)
        meter.update(0.5, 0.1)
        meter.update(0.3, None)
        self.assertEqual(meter.read(), (0.5, 0.1))
        self.assertEqual(meter.read(), (0.0, 0.0))

    def test_each_update_calls_on_change(self) -> None:
        meter = LevelMeter()
        calls = []
        meter.on_change = lambda: calls.append(True)
        meter.update(0.1, None)
        meter.update(None, 0.1)
        self.assertEqual(len(calls), 2)


class MeterTextTest(unittest.TestCase):
    """A meter line fills in proportion to the level in dB."""

    def _filled(self, peak: float) -> int:
        return meter_text("Them", peak, "mic").plain.count("█")

    def test_full_scale_fills_the_bar(self) -> None:
        self.assertEqual(self._filled(1.0), METER_WIDTH)

    def test_silence_and_the_floor_leave_the_bar_empty(self) -> None:
        self.assertEqual(self._filled(0.0), 0)
        self.assertEqual(self._filled(10 ** (FLOOR_DB / 20)), 0)
        self.assertIn("-- dB", meter_text("Them", 0.0, "mic").plain)

    def test_half_way_in_db_fills_half_the_bar(self) -> None:
        self.assertEqual(self._filled(10 ** (FLOOR_DB / 40)), METER_WIDTH // 2)

    def test_the_line_shows_the_note(self) -> None:
        self.assertIn("from the line",
                      meter_text("Them", 0.1, "from the line").plain)

    def test_the_speech_marker_lights_only_during_speech(self) -> None:
        self.assertIn("●", meter_text("Them", 0.1, "mic", True).plain)
        self.assertNotIn("●", meter_text("Them", 0.1, "mic", False).plain)


class EventTextTest(unittest.TestCase):
    """Only the events a person follows the call by get a log line."""

    def test_said_shows_who_spoke(self) -> None:
        for by, label in (("other", "Them:  "), ("agent", "Agent: "),
                          ("user", "You:   ")):
            line = event_text({"type": "line.said", "by": by, "text": "hi"})
            self.assertEqual(line.plain, f"{label}hi")

    def test_a_missing_latency_step_is_left_out(self) -> None:
        line = event_text({"type": "reply.latency", "said_seq": 5, "latency_ms": {
            "first_sound": 1100, "turn": 30, "transcribe": 80, "wait": 0,
            "claude": 600, "speech": None, "keys": None}}).plain
        self.assertEqual(line, "  spoke: first sound 1100 ms, turn 30 ms, "
                               "transcribe 80 ms, Claude 600 ms")

    def test_a_reply_of_keys_alone_has_no_first_sound(self) -> None:
        line = event_text({"type": "reply.latency", "said_seq": None,
                           "latency_ms": {
            "first_sound": None, "turn": 38, "transcribe": 137, "wait": 0,
            "claude": 1662, "speech": None, "keys": 1903}}).plain
        self.assertEqual(line, "  pressed keys: turn 38 ms, "
                               "transcribe 137 ms, Claude 1662 ms, "
                               "keys 1903 ms")

    def test_a_reply_without_sound_says_what_happened(self) -> None:
        for latency_ms, outcome in (
                ({"claude": 565}, "stayed silent"),
                ({"claude": None}, "interrupted before Claude answered")):
            with self.subTest(outcome=outcome):
                line = event_text({"type": "reply.latency", "said_seq": None,
                                   "latency_ms": {
                    "first_sound": None, "turn": 9, "transcribe": 94,
                    "wait": 0, "speech": None, "keys": None,
                    **latency_ms}}).plain
                self.assertTrue(line.startswith(f"  {outcome}: turn 9 ms"),
                                line)

    def test_state_and_debug_events_have_no_line(self) -> None:
        self.assertIsNone(event_text({"type": "call.state", "state": "speaking"}))
        self.assertIsNone(event_text({"type": "debug.detail", "code": "speaker.gap",
                                      "detail": {}}))

    def test_a_verdict_shows_the_facts_and_the_next_step(self) -> None:
        event = {"type": "call.verdict", "outcome": "partly_met",
                 "summary": "The cleaning is on the 14th.",
                 "fact": [{"description": "reference number",
                           "value": "QX 42"}],
                 "next_step": "Check the date."}
        self.assertEqual(event_text(event).plain,
                         "Verdict: goal partly met. The cleaning is on the "
                         "14th.\n          reference number: QX 42\n"
                         "          Next step: Check the date.")
        self.assertEqual(event_text({**event, "outcome": "met", "fact": [],
                                     "next_step": None}).plain,
                         "Verdict: goal met. The cleaning is on the 14th.")

    def test_every_outcome_has_words(self) -> None:
        for outcome in document("events.json")["components"]["schemas"] \
                ["VerdictOutcome"]["enum"]:
            with self.subTest(outcome=outcome):
                self.assertIn(outcome, _OUTCOMES)

    def test_dropped_music_shows_the_words_and_names_the_recording(
            self) -> None:
        event = {"type": "debug.detail", "code": "music.dropped",
                 "detail": {"heard": "Oh.", "audio_path": "/calls/x/7.flac"}}
        self.assertEqual(event_text(event).plain, "Dropped as music: Oh.")
        self.assertEqual(recorded_by(event), "other")
        self.assertEqual(recorded_by({"type": "line.said", "by": "agent",
                                      "audio_path": "/calls/x/8.flac"}),
                         "agent")


class ElapsedTextTest(unittest.TestCase):
    """Log lines start with the time since the call started."""

    def test_minutes_seconds_and_milliseconds(self) -> None:
        self.assertEqual(elapsed_text(0.0).plain, "00:00.000 ")
        self.assertEqual(elapsed_text(75.3604).plain, "01:15.360 ")
        self.assertEqual(elapsed_text(59.9996).plain, "01:00.000 ")

    def test_only_the_time_is_dim(self) -> None:
        line = log_text({"type": "line.said", "by": "other", "text": "hi"}, 1.0)
        self.assertEqual(line.plain, "00:01.000 Them:  hi")
        self.assertEqual(str(line.style), "")
        self.assertEqual([str(span.style) for span in line.spans],
                         ["dim", "bold cyan"])

    def test_an_event_without_a_line_gives_none(self) -> None:
        self.assertIsNone(log_text({"type": "call.state", "state": "ended"}, 1.0))


class AssistTextTest(unittest.TestCase):
    """An assist line shows the guidance, or what the assist changed."""

    def test_guidance_or_the_changed_settings(self) -> None:
        base = {"type": "assist.action", "by": "user", "assist_id": None,
                "text": None, "brief": None, "audio": None, "debug": None}
        self.assertEqual(event_text({**base, "text": "Be quick."}).plain,
                         "Assist from user: Be quick.")
        self.assertEqual(
            event_text({**base, "audio": {"output_mode": "none"}}).plain,
            "Assist from user: changed audio")


class KeysTextTest(unittest.TestCase):
    """A key press takes the colour of the party that pressed the keys."""

    def test_each_request_of_the_agent_has_a_line(self) -> None:
        for mode, timeout_s, start in (
                ("text", None, "Agent asks for help: "),
                ("listen_in", None, "Agent asks you to listen in: "),
                ("take_over", 30,
                 "Agent asks you to take over (waits 30 s): ")):
            with self.subTest(mode=mode):
                event = {"type": "assist.request", "assist_id": 1,
                         "mode": mode, "reason": "They want a name.",
                         "needed": [], "timeout_s": timeout_s}
                self.assertEqual(event_text(event).plain,
                                 start + "They want a name.")
                self.assertEqual(take_over_is_asked(event),
                                 mode == "take_over")

    def test_keys_take_the_colour_of_the_party(self) -> None:
        for by, style in (("agent", "bold magenta"), ("user", "bold green"),
                          ("claude", "bold yellow")):
            with self.subTest(by=by):
                line = event_text({"type": "line.keys", "by": by, "keys": "1"})
                self.assertEqual(str(line.style), style)


class AudioTextTest(unittest.TestCase):
    """The audio settings in words."""

    def test_each_mode_names_who_has_the_call(self) -> None:
        for (input_mode, output_mode), text in (
                (("agent", "agent"), "the agent is running the call"),
                (("agent+user", "agent"),
                 "you are listening in, level +6 dB"),
                (("agent+user", "user"), "you have taken over, level +6 dB"),
                (("agent", "none"), "the call is paused"),
                (("agent+user", "none"),
                 "the call is paused, you are listening in, level +6 dB")):
            with self.subTest(modes=(input_mode, output_mode)):
                self.assertEqual(audio_text(
                    {"input_mode": input_mode, "output_mode": output_mode},
                    6.0 if "user" in input_mode else None), text)

    def test_a_listener_elsewhere_has_no_level_here(self) -> None:
        self.assertEqual(audio_text({"input_mode": "agent+user",
                                     "output_mode": "agent"}),
                         "you are listening in")


class AudioChangeTextTest(unittest.TestCase):
    """The line of an audio.modify event names the change."""

    @staticmethod
    def _audio(input_mode: str, output_mode: str,
               save: bool = False) -> dict:
        return {"input_mode": input_mode, "output_mode": output_mode,
                "save": save}

    def test_each_change_of_who_has_the_call(self) -> None:
        agent = self._audio("agent", "agent")
        listening = self._audio("agent+user", "agent")
        taken = self._audio("agent+user", "user")
        paused = self._audio("agent", "none")
        for before, after, text in (
                (agent, listening, "User began listening"),
                (listening, agent, "User stopped listening"),
                (listening, taken, "User took over"),
                (taken, listening,
                 "User handed the call back and kept listening"),
                (taken, agent, "User handed the call back"),
                (agent, paused, "Call paused"),
                (paused, agent, "Call resumed"),
                (None, listening, "User began listening")):
            with self.subTest(text=text):
                self.assertEqual(audio_change_text(before, after), text)

    def test_a_change_within_a_mode_names_the_setting(self) -> None:
        listening = self._audio("agent+user", "agent")
        self.assertEqual(audio_change_text(
            self._audio("agent", "user"), self._audio("agent+user", "user")),
            "User began listening")
        self.assertEqual(audio_change_text(
            listening, self._audio("agent+user", "agent", save=True)),
            "Started recording")


class HoldTextTest(unittest.TestCase):
    """Only a change of hold gets a line."""

    def test_the_line_of_each_state(self) -> None:
        for state, is_on_hold, text in (
                ("listening.hold", False, "On hold: music started"),
                ("listening.hold", True, None),
                ("speaking", True, None),
                ("listening.speech", True, "Off hold"),
                ("listening.speech", False, None)):
            with self.subTest(state=state, is_on_hold=is_on_hold):
                line = event_text({"type": "call.state", "state": state},
                                  is_on_hold=is_on_hold)
                self.assertEqual(None if line is None else line.plain, text)
