"""Targeted deterministic QA tests for hardened validators, stream parsers, and DFL ball fields."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loaders.common_schema import EVENT_FIELDS, TRACKING_FIELDS
from loaders.metrica import MetricaGameFiles, normalize_game
from validation.validate_events import validate_match_events
from validation.validate_tracking import validate_tracking_file


def _write_csv(path: Path, header: tuple[str, ...], rows: list[list[str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return path


def _valid_tracking_row(**overrides: str) -> list[str]:
    base = {
        "dataset": "dfl_idsse",
        "match_id": "M1",
        "period": "1",
        "frame_id": "100",
        "timestamp_s": "0.0000",
        "fps": "25.00",
        "entity_id": "dfl_idsse:M1:player:P1",
        "entity_type": "player",
        "team_id": "dfl_idsse:M1:team:T1",
        "role": "LV",
        "jersey_number": "3",
        "native_x": "0.0",
        "native_y": "0.0",
        "native_unit": "m",
        "native_coordinate_system": "dfl_center_y_up_m",
        "x_m": "52.5",
        "y_m": "34.0",
        "pitch_length_m": "105.00",
        "pitch_width_m": "68.00",
        "speed_mps": "3.0",
        "vx_mps": "3.0",
        "vy_mps": "0.0",
        "is_observed": "true",
        "source_record_id": "P1:100",
        "coordinate_transform_id": "dfl_center_y_up_to_goalx_top_left_m",
        "z_native": "",
        "ball_status": "",
        "ball_possession": "",
    }
    base.update(overrides)
    return [base[k] for k in TRACKING_FIELDS]


def _valid_event_row(**overrides: str) -> list[str]:
    base = {
        "dataset": "dfl_idsse",
        "match_id": "M1",
        "event_id": "dfl_idsse:M1:event:E1",
        "period": "1",
        "timestamp_s": "0.0000",
        "frame_id": "100",
        "event_type": "Play",
        "event_subtype": "Pass",
        "team_id": "dfl_idsse:M1:team:T1",
        "player_id": "dfl_idsse:M1:player:P1",
        "start_x_m": "52.5",
        "start_y_m": "34.0",
        "end_x_m": "",
        "end_y_m": "",
        "source_event_id": "E1",
        "source_record_id": "ev.xml:E1",
    }
    base.update(overrides)
    return [base[k] for k in EVENT_FIELDS]


def _setup_event_match(tmp_path: Path, event_rows: list[list[str]]) -> Path:
    mdir = tmp_path / "dfl_idsse" / "M1"
    _write_csv(
        mdir / "tracking_p1.csv",
        TRACKING_FIELDS,
        [
            _valid_tracking_row(frame_id="100", timestamp_s="0.0000"),
            _valid_tracking_row(frame_id="101", timestamp_s="0.0400", x_m="52.6"),
            _valid_tracking_row(frame_id="102", timestamp_s="0.0800", x_m="52.7"),
        ],
    )
    _write_csv(mdir / "events.csv", EVENT_FIELDS, event_rows)
    return mdir


# ---- Section 2: Event validator tests ----

def test_event_validator_valid_synchronization(tmp_path: Path):
    mdir = _setup_event_match(
        tmp_path,
        [
            _valid_event_row(event_id="e1", frame_id="100", timestamp_s="0.0100", source_event_id="1"),
            _valid_event_row(event_id="e2", frame_id="102", timestamp_s="0.0950", source_event_id="2"),
        ],
    )
    rep = validate_match_events(mdir, max_sync_tolerance_s=0.04)
    assert rep["passed"] is True
    assert rep["hard_failures"] == []
    assert rep["sync_coverage"] == pytest.approx(1.0)
    assert rep["max_abs_time_delta_s"] == pytest.approx(0.015)


def test_event_validator_fails_on_missing_matched_frame_without_inflating_coverage(tmp_path: Path):
    mdir = _setup_event_match(
        tmp_path,
        [_valid_event_row(frame_id="999", timestamp_s="0.0400")],
    )
    rep = validate_match_events(mdir)
    assert rep["passed"] is False
    assert rep["frame_id_populated_events"] == 1
    assert rep["frame_matched_events"] == 0
    assert rep["tolerance_compliant_events"] == 0
    assert rep["sync_coverage"] == pytest.approx(0.0)
    assert rep["missing_matched_frames"] == 1
    assert any("missing_matched_frames" in f for f in rep["hard_failures"])


def test_event_validator_fails_on_sync_tolerance_violation(tmp_path: Path):
    mdir = _setup_event_match(
        tmp_path,
        [_valid_event_row(frame_id="100", timestamp_s="0.2500")],
    )
    rep = validate_match_events(mdir, max_sync_tolerance_s=0.04)
    assert rep["passed"] is False
    assert rep["frame_id_populated_events"] == 1
    assert rep["frame_matched_events"] == 1
    assert rep["tolerance_compliant_events"] == 0
    assert rep["sync_coverage"] == pytest.approx(1.0)
    assert rep["tolerance_sync_coverage"] == pytest.approx(0.0)
    assert rep["sync_tolerance_violations"] == 1
    assert rep["max_abs_time_delta_s"] == pytest.approx(0.25)


def test_event_validator_fails_on_non_monotonic_timestamp(tmp_path: Path):
    mdir = _setup_event_match(
        tmp_path,
        [
            _valid_event_row(event_id="e1", frame_id="102", timestamp_s="0.0800", source_event_id="1"),
            _valid_event_row(event_id="e2", frame_id="100", timestamp_s="0.0000", source_event_id="2"),
        ],
    )
    rep = validate_match_events(mdir)
    assert rep["passed"] is False
    assert rep["non_monotonic_within_period"] == 1


def test_event_validator_fails_on_out_of_bounds_event_coord(tmp_path: Path):
    mdir = _setup_event_match(
        tmp_path,
        [_valid_event_row(frame_id="100", timestamp_s="0.0000", start_x_m="150.0", start_y_m="34.0")],
    )
    rep = validate_match_events(mdir)
    assert rep["passed"] is False
    assert rep["oob_coords"] == 1


def test_event_validator_accepts_legitimate_unsynchronized_events(tmp_path: Path):
    mdir = _setup_event_match(
        tmp_path,
        [
            _valid_event_row(event_id="e0", event_type="KickOff", period="1", frame_id="", timestamp_s="-0.5000", source_event_id="0"),
            _valid_event_row(event_id="e1", event_type="Play", period="1", frame_id="101", timestamp_s="0.0400", source_event_id="1"),
            _valid_event_row(event_id="e2", event_type="FinalWhistle", period="1", frame_id="", timestamp_s="1.5000", source_event_id="2"),
            _valid_event_row(event_id="e3", event_type="Substitution", period="", frame_id="", timestamp_s="", start_x_m="", start_y_m="", source_event_id="3"),
        ],
    )
    rep = validate_match_events(mdir)
    assert rep["passed"] is True
    assert rep["hard_failures"] == []
    assert rep["synced_events"] == 1
    assert rep["unsynced_events"] == 3
    assert rep["unsynced_breakdown"] == {
        "pre_period_start": 1,
        "post_period_end": 1,
        "inter_period_or_no_period": 1,
        "in_span_unmatched": 0,
    }
    assert any("legitimate_boundary_or_halftime_unsynced:3" in w for w in rep["warnings"])


# ---- Section 3: Tracking validator hardening tests ----

def test_tracking_validator_catches_malformed_row_and_invalid_fields(tmp_path: Path):
    bad_width = _write_csv(
        tmp_path / "bad_width.csv",
        TRACKING_FIELDS,
        [_valid_tracking_row()[:-2]],
    )
    r_w = validate_tracking_file(bad_width, require_latest_schema=True)
    assert r_w["passed"] is False and r_w["malformed_row_width"] == 1

    bad_obs = _write_csv(
        tmp_path / "bad_obs.csv",
        TRACKING_FIELDS,
        [_valid_tracking_row(is_observed="yes")],
    )
    r_o = validate_tracking_file(bad_obs, require_latest_schema=True)
    assert r_o["passed"] is False and r_o["invalid_is_observed"] == 1

    missing_req = _write_csv(
        tmp_path / "missing_req.csv",
        TRACKING_FIELDS,
        [_valid_tracking_row(entity_id="")],
    )
    r_req = validate_tracking_file(missing_req, require_latest_schema=True)
    assert r_req["passed"] is False and r_req["missing_required_fields"] == 1

    bad_kin = _write_csv(
        tmp_path / "bad_kin.csv",
        TRACKING_FIELDS,
        [_valid_tracking_row(speed_mps="nan", vx_mps="inf")],
    )
    r_k = validate_tracking_file(bad_kin, require_latest_schema=True)
    assert r_k["passed"] is False and r_k["non_finite_optional_kinematics"] == 2

    neg_spd = _write_csv(
        tmp_path / "neg_spd.csv",
        TRACKING_FIELDS,
        [_valid_tracking_row(speed_mps="-1.5")],
    )
    r_ns = validate_tracking_file(neg_spd, require_latest_schema=True)
    assert r_ns["passed"] is False and r_ns["negative_speed_rows"] == 1


def test_tracking_validator_enforces_observed_position_consistency_and_oob_tiers(tmp_path: Path):
    inconsistent = _write_csv(
        tmp_path / "inconsistent.csv",
        TRACKING_FIELDS,
        [
            _valid_tracking_row(frame_id="100", is_observed="true", x_m="", y_m=""),
            _valid_tracking_row(frame_id="101", timestamp_s="0.04", is_observed="false", x_m="10.0", y_m="10.0"),
        ],
    )
    r_inc = validate_tracking_file(inconsistent, require_latest_schema=True)
    assert r_inc["passed"] is False
    assert r_inc["observed_missing_or_nonfinite_pos"] == 1
    assert r_inc["unobserved_has_position"] == 1

    # Plausible run-off (>5m, <=50m) & extreme speed -> PASS with warnings, values preserved
    runoff = _write_csv(
        tmp_path / "runoff.csv",
        TRACKING_FIELDS,
        [_valid_tracking_row(x_m="110.2", speed_mps="18.5")],
    )
    r_ro = validate_tracking_file(runoff, require_latest_schema=True)
    assert r_ro["passed"] is True
    assert r_ro["out_of_bounds_beyond_5m"] == 1
    assert r_ro["extreme_player_speed_gt_14mps"] == 1
    assert len(r_ro["warnings"]) == 2

    # Gross scale explosion (>50m outside pitch) -> HARD FAILURE
    gross = _write_csv(
        tmp_path / "gross.csv",
        TRACKING_FIELDS,
        [_valid_tracking_row(x_m="250.0")],
    )
    r_gr = validate_tracking_file(gross, require_latest_schema=True)
    assert r_gr["passed"] is False and r_gr["hard_out_of_bounds_50m"] == 1


# ---- Section 4: Stream parser hardening tests ----

def test_metrica_standard_csv_raises_on_unequal_row_counts(tmp_path: Path):
    gdir = tmp_path / "Sample_Game_Mismatch"
    gdir.mkdir()
    home = gdir / "Sample_Game_Mismatch_RawTrackingData_Home_Team.csv"
    away = gdir / "Sample_Game_Mismatch_RawTrackingData_Away_Team.csv"
    home.write_text(
        ",,,Home,,,\n,,,1,,,\nPeriod,Frame,Time [s],Player1,,Ball,\n"
        "1,1,0.04,0.2,0.5,0.5,0.5\n"
        "1,2,0.08,0.21,0.5,0.5,0.5\n",
        encoding="utf-8",
    )
    away.write_text(
        ",,,Away,,,\n,,,15,,,\nPeriod,Frame,Time [s],Player15,,Ball,\n"
        "1,1,0.04,0.8,0.5,0.5,0.5\n",
        encoding="utf-8",
    )
    game = MetricaGameFiles("Sample_Game_Mismatch", "standard_csv", gdir, home_csv=home, away_csv=away)
    with pytest.raises(ValueError, match="row count mismatch"):
        normalize_game(game, tmp_path / "out", compress=False)


def test_metrica_fifa_epts_raises_on_slot_token_count_mismatch(tmp_path: Path):
    gdir = tmp_path / "Sample_Game_EPTS_Bad"
    gdir.mkdir()
    meta_xml = gdir / "Sample_Game_EPTS_Bad_metadata.xml"
    trk_txt = gdir / "Sample_Game_EPTS_Bad_tracking.txt"
    meta_xml.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<main>
  <Metadata>
    <GlobalConfig>
      <FrameRate>25</FrameRate>
      <ProviderGlobalParameters>
        <ProviderParameter><Name>first_half_start</Name><Value>1</Value></ProviderParameter>
        <ProviderParameter><Name>first_half_end</Name><Value>1</Value></ProviderParameter>
      </ProviderGlobalParameters>
    </GlobalConfig>
    <Sessions><Session id="s1"><FieldSize><Width>105</Width><Height>68</Height></FieldSize></Session></Sessions>
    <Teams><Team id="TA"><Name>A</Name></Team></Teams>
    <Players>
      <Player id="P1" teamId="TA"><Name>P1</Name><ShirtNumber>1</ShirtNumber></Player>
      <Player id="P2" teamId="TA"><Name>P2</Name><ShirtNumber>2</ShirtNumber></Player>
    </Players>
    <PlayerChannels>
      <PlayerChannel channelId="x" id="c1_x" playerId="P1"/><PlayerChannel channelId="y" id="c1_y" playerId="P1"/>
      <PlayerChannel channelId="x" id="c2_x" playerId="P2"/><PlayerChannel channelId="y" id="c2_y" playerId="P2"/>
    </PlayerChannels>
  </Metadata>
  <DataFormatSpecifications>
    <DataFormatSpecification startFrame="1" endFrame="1" separator=":">
      <StringRegister name="frameCount"/>
      <SplitRegister separator=";">
        <SplitRegister separator=","><PlayerChannelRef playerChannelId="c1_x"/><PlayerChannelRef playerChannelId="c1_y"/></SplitRegister>
        <SplitRegister separator=","><PlayerChannelRef playerChannelId="c2_x"/><PlayerChannelRef playerChannelId="c2_y"/></SplitRegister>
      </SplitRegister>
      <SplitRegister separator=","><BallChannelRef channelId="x"/><BallChannelRef channelId="y"/></SplitRegister>
    </DataFormatSpecification>
  </DataFormatSpecifications>
</main>
""",
        encoding="utf-8",
    )
    # Metadata expects 2 player slots, tracking line provides only 1!
    trk_txt.write_text("1:0.20,0.50:0.50,0.50\n", encoding="utf-8")
    game = MetricaGameFiles("Sample_Game_EPTS_Bad", "fifa_epts", gdir, metadata_xml=meta_xml, tracking_txt=trk_txt)
    with pytest.raises(ValueError, match="slot/token length mismatch"):
        normalize_game(game, tmp_path / "out", compress=False)


# ---- Part A5: Metrica native Time [s] clock consistency tests ----

def test_metrica_standard_csv_clock_handles_frame_gaps_and_period_resets(tmp_path: Path):
    gdir = tmp_path / "Sample_Game_ClockOK"
    gdir.mkdir()
    home = gdir / "Sample_Game_ClockOK_RawTrackingData_Home_Team.csv"
    away = gdir / "Sample_Game_ClockOK_RawTrackingData_Away_Team.csv"
    # Period 1 has a frame gap (frame 1 -> frame 6 = +0.20s); Period 2 resets elapsed clock cleanly
    content = (
        ",,,Home,,,\n,,,1,,,\nPeriod,Frame,Time [s],Player1,,Ball,\n"
        "1,1,0.04,0.2,0.5,0.5,0.5\n"
        "1,6,0.24,0.25,0.5,0.5,0.5\n"
        "2,100,4.00,0.8,0.5,0.5,0.5\n"
        "2,101,4.04,0.79,0.5,0.5,0.5\n"
    )
    home.write_text(content, encoding="utf-8")
    away.write_text(content.replace("Home", "Away").replace("Player1", "Player15"), encoding="utf-8")
    game = MetricaGameFiles("Sample_Game_ClockOK", "standard_csv", gdir, home_csv=home, away_csv=away)
    rep = normalize_game(game, tmp_path / "out", compress=False)
    assert rep["max_native_clock_residual_s"] == pytest.approx(0.0)


def test_metrica_standard_csv_raises_on_inconsistent_native_clock(tmp_path: Path):
    gdir = tmp_path / "Sample_Game_ClockBad"
    gdir.mkdir()
    home = gdir / "Sample_Game_ClockBad_RawTrackingData_Home_Team.csv"
    away = gdir / "Sample_Game_ClockBad_RawTrackingData_Away_Team.csv"
    # Frame 2 claims Time [s] = 0.50 instead of 0.08 -> inconsistent clock
    content = (
        ",,,Home,,,\n,,,1,,,\nPeriod,Frame,Time [s],Player1,,Ball,\n"
        "1,1,0.04,0.2,0.5,0.5,0.5\n"
        "1,2,0.50,0.25,0.5,0.5,0.5\n"
    )
    home.write_text(content, encoding="utf-8")
    away.write_text(content.replace("Home", "Away").replace("Player1", "Player15"), encoding="utf-8")
    game = MetricaGameFiles("Sample_Game_ClockBad", "standard_csv", gdir, home_csv=home, away_csv=away)
    with pytest.raises(ValueError, match="Inconsistent Metrica Time"):
        normalize_game(game, tmp_path / "out", compress=False)
