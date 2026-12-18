"""Deterministic unit and integration tests for DFL/IDSSE and Metrica data adapters.

All tests operate on tiny synthetic fixtures with known exact outputs and do not
depend on downloaded external datasets.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from loaders.common_schema import (
    EVENT_FIELDS,
    TRACKING_FIELDS,
    VALID_ENTITY_TYPES,
    iter_csv_rows,
    make_entity_id,
    make_event_id,
    make_team_id,
)
from loaders.coordinates import (
    TRANSFORM_DFL_EVENT_TO_GOALX,
    TRANSFORM_DFL_TRACKING_TO_GOALX,
    TRANSFORM_METRICA_TO_GOALX,
    dfl_event_to_goalx,
    dfl_tracking_to_goalx,
    goalx_to_dfl_event,
    goalx_to_dfl_tracking,
    goalx_to_metrica,
    metrica_to_goalx,
)
from loaders.dfl_idsse import DFLMatchFiles, inspect_match_metadata, normalize_match
from loaders.metrica import MetricaGameFiles, normalize_game
from validation.validate_events import validate_match_events
from validation.validate_tracking import validate_tracking_file


def test_dfl_tracking_and_event_coordinate_roundtrip():
    # Centre -> (52.5, 34.0); top touchline (+34 in DFL) -> y_m = 0.0; bottom (-34) -> y_m = 68.0
    gx, gy = dfl_tracking_to_goalx(0.0, 0.0)
    assert (float(gx), float(gy)) == pytest.approx((52.5, 34.0))

    gx_top, gy_top = dfl_tracking_to_goalx(-52.5, 34.0)
    assert (float(gx_top), float(gy_top)) == pytest.approx((0.0, 0.0))

    gx_bot, gy_bot = dfl_tracking_to_goalx(52.5, -34.0)
    assert (float(gx_bot), float(gy_bot)) == pytest.approx((105.0, 68.0))

    pts_x = np.array([-40.2, 0.0, 17.02, 51.3])
    pts_y = np.array([-33.5, 0.0, 30.66, 22.1])
    cx, cy = dfl_tracking_to_goalx(pts_x, pts_y)
    rx, ry = goalx_to_dfl_tracking(cx, cy)
    assert np.allclose(rx, pts_x)
    assert np.allclose(ry, pts_y)

    # Event bottom-left (+y up) agrees with tracking (+52.5, +34.0) after canonicalizing
    ex, ey = dfl_event_to_goalx(pts_x + 52.5, pts_y + 34.0)
    assert np.allclose(ex, cx)
    assert np.allclose(ey, cy)
    erx, ery = goalx_to_dfl_event(ex, ey)
    assert np.allclose(erx, pts_x + 52.5)
    assert np.allclose(ery, pts_y + 34.0)


def test_metrica_coordinate_conversion_and_roundtrip():
    assert tuple(map(float, metrica_to_goalx(0.0, 0.0))) == pytest.approx((0.0, 0.0))
    assert tuple(map(float, metrica_to_goalx(0.5, 0.5))) == pytest.approx((52.5, 34.0))
    assert tuple(map(float, metrica_to_goalx(1.0, 1.0))) == pytest.approx((105.0, 68.0))

    xs = np.array([0.05, 0.45472, 0.91])
    ys = np.array([0.176, 0.38709, 0.89])
    gx, gy = metrica_to_goalx(xs, ys, pitch_length_m=105.0, pitch_width_m=68.0)
    rx, ry = goalx_to_metrica(gx, gy, pitch_length_m=105.0, pitch_width_m=68.0)
    assert np.allclose(rx, xs)
    assert np.allclose(ry, ys)


def test_id_namespacing_prevents_cross_match_collisions():
    e1 = make_entity_id("dfl_idsse", "DFL-MAT-A", "P1", "player")
    e2 = make_entity_id("dfl_idsse", "DFL-MAT-B", "P1", "player")
    e3 = make_entity_id("metrica", "Sample_Game_1", "Player1", "player")
    e4 = make_entity_id("metrica", "Sample_Game_2", "Player1", "player")
    assert len({e1, e2, e3, e4}) == 4

    assert make_team_id("metrica", "Sample_Game_1", "Home") != make_team_id("metrica", "Sample_Game_2", "Home")
    assert make_team_id("metrica", "Sample_Game_1", None) is None
    assert make_event_id("dfl_idsse", "M1", "10") != make_event_id("dfl_idsse", "M2", "10")

    with pytest.raises(ValueError):
        make_entity_id("dfl_idsse", "M1", "P1", "invalid_type")


def _build_dfl_fixture(tmp_path: Path) -> DFLMatchFiles:
    mi = tmp_path / "DFL_02_01_matchinformation_DFL-COM-000001_DFL-MAT-TEST01.xml"
    mi.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<PutDataRequest>
  <MatchInformation>
    <General CompetitionId="DFL-COM-000001" CompetitionName="Bundesliga" Season="2022/2023"
             MatchId="DFL-MAT-TEST01" MatchTitle="Home:Away"
             HomeTeamId="T_HOME" HomeTeamName="Home FC" GuestTeamId="T_AWAY" GuestTeamName="Away FC" />
    <Environment PitchX="105.00" PitchY="68.00" />
    <Teams>
      <Team TeamId="T_HOME" TeamName="Home FC" Role="home">
        <Players>
          <Player PersonId="P_GK" ShirtNumber="1" PlayingPosition="TW" Starting="true" />
          <Player PersonId="P_LB" ShirtNumber="3" PlayingPosition="LV" Starting="true" />
        </Players>
      </Team>
      <Team TeamId="T_AWAY" TeamName="Away FC" Role="guest">
        <Players>
          <Player PersonId="P_ST" ShirtNumber="9" PlayingPosition="STZ" Starting="true" />
        </Players>
      </Team>
    </Teams>
    <Referees>
      <Referee PersonId="R_MAIN" Role="referee" />
    </Referees>
  </MatchInformation>
</PutDataRequest>
""",
        encoding="utf-8",
    )

    pos = tmp_path / "DFL_04_03_positions_raw_observed_DFL-COM-000001_DFL-MAT-TEST01.xml"
    pos.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<PutDataRequest>
  <Positions>
    <FrameSet GameSection="firstHalf" MatchId="DFL-MAT-TEST01" TeamId="T_HOME" PersonId="P_GK">
      <Frame N="100" T="2023-05-27T13:30:00.000+00:00" X="-40.00" Y="0.00" S="0.00" />
      <Frame N="101" T="2023-05-27T13:30:00.040+00:00" X="-39.90" Y="0.00" S="9.00" />
      <Frame N="105" T="2023-05-27T13:30:00.200+00:00" X="-39.50" Y="0.00" S="7.20" />
    </FrameSet>
    <FrameSet GameSection="firstHalf" MatchId="DFL-MAT-TEST01" TeamId="T_HOME" PersonId="P_LB">
      <Frame N="100" T="2023-05-27T13:30:00.000+00:00" X="-10.00" Y="20.00" S="3.60" />
      <Frame N="101" T="2023-05-27T13:30:00.040+00:00" X="-9.80" Y="20.00" S="18.00" />
    </FrameSet>
    <FrameSet GameSection="firstHalf" MatchId="DFL-MAT-TEST01" TeamId="referee" PersonId="R_MAIN">
      <Frame N="100" T="2023-05-27T13:30:00.000+00:00" X="0.00" Y="-5.00" S="0.00" />
    </FrameSet>
    <FrameSet GameSection="firstHalf" MatchId="DFL-MAT-TEST01" TeamId="BALL" PersonId="B_1">
      <Frame N="100" T="2023-05-27T13:30:00.000+00:00" X="-10.00" Y="20.00" Z="0.15" S="0.00" BallPossession="1" BallStatus="1" />
      <Frame N="101" T="2023-05-27T13:30:00.040+00:00" X="-9.50" Y="19.80" Z="2.45" S="36.00" BallPossession="2" BallStatus="0" />
    </FrameSet>
    <FrameSet GameSection="secondHalf" MatchId="DFL-MAT-TEST01" TeamId="BALL" PersonId="B_1">
      <Frame N="2000" T="2023-05-27T14:30:00.000+00:00" X="0.00" Y="0.00" Z="0.00" S="0.00" BallPossession="1" BallStatus="1" />
    </FrameSet>
  </Positions>
</PutDataRequest>
""",
        encoding="utf-8",
    )

    ev = tmp_path / "DFL_03_02_events_raw_DFL-COM-000001_DFL-MAT-TEST01.xml"
    # Note: local timezone +02:00 (15:30:00.040+02:00 == 13:30:00.040+00:00), out-of-order + Delete record
    ev.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<PutDataRequest>
  <Event MatchId="DFL-MAT-TEST01" EventId="E2" EventTime="2023-05-27T15:30:00.040+02:00" X-Position="42.70" Y-Position="54.00">
    <Play Player="P_LB" Team="T_HOME"><Pass/></Play>
  </Event>
  <Event MatchId="DFL-MAT-TEST01" EventId="E_DEL" EventTime="2023-05-27T15:30:00.020+02:00">
    <Delete/>
  </Event>
  <Event MatchId="DFL-MAT-TEST01" EventId="E1" EventTime="2023-05-27T15:30:00.000+02:00" X-Position="42.50" Y-Position="54.00">
    <KickOff GameSection="firstHalf"><Play Player="P_LB" Team="T_HOME"><Pass/></Play></KickOff>
  </Event>
  <Event MatchId="DFL-MAT-TEST01" EventId="E_OUT" EventTime="2023-05-27T15:35:00.000+02:00" X-Position="52.50" Y-Position="34.00">
    <OtherBallAction Player="P_LB" Team="T_HOME"/>
  </Event>
</PutDataRequest>
""",
        encoding="utf-8",
    )
    return DFLMatchFiles("DFL-MAT-TEST01", "DFL-COM-000001", mi, ev, pos)


def test_dfl_streaming_adapter_entities_velocity_gaps_and_event_sync(tmp_path: Path):
    mf = _build_dfl_fixture(tmp_path)
    meta = inspect_match_metadata(mf.matchinfo_path)
    assert meta["pitch_length_m"] == 105.0
    assert meta["players"]["P_GK"]["entity_type"] == "goalkeeper"

    out_dir = tmp_path / "norm"
    report = normalize_match(mf, out_dir, compress=False)
    assert report["events"]["deleted_records_skipped"] == 1
    assert report["events"]["events_written"] == 3
    assert report["events"]["events_synced_to_frame"] == 2
    assert report["events"]["events_without_frame_match"] == 1

    p1_rows = list(iter_csv_rows(report["outputs"]["tracking_by_period"]["1"]))
    assert tuple(p1_rows[0].keys()) == TRACKING_FIELDS

    # Check entity typing & km/h -> m/s conversion & gap handling
    gk_rows = [r for r in p1_rows if r["entity_type"] == "goalkeeper"]
    assert len(gk_rows) == 3
    assert float(gk_rows[1]["speed_mps"]) == pytest.approx(2.5)  # 9.00 km/h / 3.6
    assert float(gk_rows[1]["vx_mps"]) == pytest.approx(2.5)     # +0.10 m / 0.04 s
    assert gk_rows[2]["vx_mps"] == ""  # gap from frame 101 -> 105: do not compute velocity across gap

    lb_rows = [r for r in p1_rows if r["role"] == "LV"]
    assert float(lb_rows[0]["x_m"]) == pytest.approx(42.5)  # -10 + 52.5
    assert float(lb_rows[0]["y_m"]) == pytest.approx(14.0)  # 34 - 20 (Y-flipped to top-left!)
    assert lb_rows[0]["coordinate_transform_id"] == TRANSFORM_DFL_TRACKING_TO_GOALX

    ball_rows = [r for r in p1_rows if r["entity_type"] == "ball"]
    assert all(r["team_id"] == "" for r in ball_rows)
    assert float(ball_rows[1]["speed_mps"]) == pytest.approx(10.0)  # 36 km/h / 3.6
    # Verify DFL source-native ball attributes preserved on ball rows and empty on non-ball rows
    assert float(ball_rows[0]["z_native"]) == pytest.approx(0.15)
    assert float(ball_rows[1]["z_native"]) == pytest.approx(2.45)
    assert ball_rows[0]["ball_status"] == "1" and ball_rows[1]["ball_status"] == "0"
    assert ball_rows[0]["ball_possession"] == "1" and ball_rows[1]["ball_possession"] == "2"
    assert all(r["z_native"] == "" and r["ball_status"] == "" and r["ball_possession"] == "" for r in gk_rows)
    assert report["ball_attributes"]["z_native_range"] == [0.0, 2.45]
    assert report["ball_attributes"]["z_native_unit"] == "unspecified_in_authoritative_source_docs"

    # Period 2 timestamp resets to 0.0
    p2_rows = list(iter_csv_rows(report["outputs"]["tracking_by_period"]["2"]))
    assert float(p2_rows[0]["timestamp_s"]) == pytest.approx(0.0)

    # Check events sorted chronologically and canonical coordinates align with LB tracking!
    ev_rows = list(iter_csv_rows(report["outputs"]["events"]))
    assert [r["source_event_id"] for r in ev_rows] == ["E1", "E2", "E_OUT"]
    assert ev_rows[0]["frame_id"] == "100"
    assert ev_rows[1]["frame_id"] == "101"
    assert ev_rows[2]["frame_id"] == ""  # outside tracking span -> never fabricated
    assert float(ev_rows[1]["start_x_m"]) == pytest.approx(42.7)
    assert float(ev_rows[1]["start_y_m"]) == pytest.approx(14.0)  # 68 - 54 = 14.0 matches LB!

    # Run independent validators on normalized outputs
    v_trk = validate_tracking_file(report["outputs"]["tracking_by_period"]["1"], require_latest_schema=True)
    assert v_trk["passed"] is True
    v_ev = validate_match_events(out_dir / "dfl_idsse" / "DFL-MAT-TEST01")
    assert v_ev["passed"] is True
    assert v_ev["diagnostic_median_sync_player_distance_m"] == pytest.approx(0.0)


def test_metrica_standard_csv_adapter_preserves_missing_ball_and_syncs_events(tmp_path: Path):
    gdir = tmp_path / "Sample_Game_T1"
    gdir.mkdir()
    home = gdir / "Sample_Game_T1_RawTrackingData_Home_Team.csv"
    away = gdir / "Sample_Game_T1_RawTrackingData_Away_Team.csv"
    ev = gdir / "Sample_Game_T1_RawEventsData.csv"

    home.write_text(
        ",,,Home,,Home,,,\n"
        ",,,11,,2,,,\n"
        "Period,Frame,Time [s],Player11,,Player2,,Ball,\n"
        "1,1,0.04,0.1,0.5,0.4,0.2,0.4,0.2\n"
        "1,2,0.08,0.1,0.5,NaN,NaN,NaN,NaN\n"
        "2,10,0.40,0.9,0.5,0.6,0.8,0.5,0.5\n",
        encoding="utf-8",
    )
    away.write_text(
        ",,,Away,,,\n"
        ",,,25,,,\n"
        "Period,Frame,Time [s],Player25,,Ball,\n"
        "1,1,0.04,0.9,0.5,0.4,0.2\n"
        "1,2,0.08,0.9,0.5,NaN,NaN\n"
        "2,10,0.40,0.1,0.5,0.5,0.5\n",
        encoding="utf-8",
    )
    ev.write_text(
        "Team,Type,Subtype,Period,Start Frame,Start Time [s],End Frame,End Time [s],From,To,Start X,Start Y,End X,End Y\n"
        "Home,PASS,,1,1,0.04,2,0.08,Player2,Player11,0.4,0.2,0.1,0.5\n",
        encoding="utf-8",
    )

    game = MetricaGameFiles("Sample_Game_T1", "standard_csv", gdir, home_csv=home, away_csv=away, events_csv=ev)
    out_dir = tmp_path / "norm"
    rep = normalize_game(game, out_dir, compress=False)
    assert rep["ball_observed_frames"] == 2
    assert rep["ball_missing_frames"] == 1

    p1 = list(iter_csv_rows(rep["outputs"]["tracking_by_period"]["1"]))
    assert tuple(p1[0].keys()) == TRACKING_FIELDS
    # Frame 2 ball must be present as unobserved (never silently interpolated)
    ball_f2 = [r for r in p1 if r["entity_type"] == "ball" and r["frame_id"] == "2"]
    assert len(ball_f2) == 1
    assert ball_f2[0]["is_observed"] == "false"
    assert ball_f2[0]["x_m"] == "" and ball_f2[0]["y_m"] == ""

    # Period 2 timestamp resets to 0.0 at frame 10
    p2 = list(iter_csv_rows(rep["outputs"]["tracking_by_period"]["2"]))
    assert float(p2[0]["timestamp_s"]) == pytest.approx(0.0)
    assert p2[0]["coordinate_transform_id"] == TRANSFORM_METRICA_TO_GOALX

    # Event coordinates match Player2 tracking at frame 1
    v_ev = validate_match_events(out_dir / "metrica" / "Sample_Game_T1")
    assert v_ev["passed"] is True
    assert v_ev["diagnostic_median_sync_player_distance_m"] == pytest.approx(0.0)
    assert all(r["z_native"] == "" and r["ball_status"] == "" and r["ball_possession"] == "" for r in p1)
    assert rep["max_native_clock_residual_s"] == pytest.approx(0.0)


def test_metrica_fifa_epts_adapter_handles_substitutions_and_goalkeepers(tmp_path: Path):
    gdir = tmp_path / "Sample_Game_T3"
    gdir.mkdir()
    meta_xml = gdir / "Sample_Game_T3_metadata.xml"
    trk_txt = gdir / "Sample_Game_T3_tracking.txt"
    ev_json = gdir / "Sample_Game_T3_events.json"

    meta_xml.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<main>
  <Metadata>
    <GlobalConfig>
      <FrameRate>25</FrameRate>
      <ProviderGlobalParameters>
        <ProviderParameter><Name>first_half_start</Name><Value>1</Value></ProviderParameter>
        <ProviderParameter><Name>first_half_end</Name><Value>2</Value></ProviderParameter>
        <ProviderParameter><Name>second_half_start</Name><Value>3</Value></ProviderParameter>
        <ProviderParameter><Name>second_half_end</Name><Value>3</Value></ProviderParameter>
      </ProviderGlobalParameters>
    </GlobalConfig>
    <Sessions><Session id="s1"><FieldSize><Width>105</Width><Height>68</Height></FieldSize></Session></Sessions>
    <Teams>
      <Team id="TA"><Name>Team A</Name></Team>
      <Team id="TB"><Name>Team B</Name></Team>
    </Teams>
    <Players>
      <Player id="P1" teamId="TA"><Name>GK A</Name><ShirtNumber>1</ShirtNumber>
        <ProviderPlayerParameters><ProviderParameter><Name>position_type</Name><Value>Goalkeeper</Value></ProviderParameter></ProviderPlayerParameters>
      </Player>
      <Player id="P2" teamId="TB"><Name>Out B</Name><ShirtNumber>9</ShirtNumber>
        <ProviderPlayerParameters><ProviderParameter><Name>position_type</Name><Value>Center Forward</Value></ProviderParameter></ProviderPlayerParameters>
      </Player>
      <Player id="P3" teamId="TB"><Name>Sub B</Name><ShirtNumber>19</ShirtNumber>
        <ProviderPlayerParameters><ProviderParameter><Name>position_type</Name><Value>Center Forward</Value></ProviderParameter></ProviderPlayerParameters>
      </Player>
    </Players>
    <PlayerChannels>
      <PlayerChannel channelId="x" id="c1_x" playerId="P1"/>
      <PlayerChannel channelId="y" id="c1_y" playerId="P1"/>
      <PlayerChannel channelId="x" id="c2_x" playerId="P2"/>
      <PlayerChannel channelId="y" id="c2_y" playerId="P2"/>
      <PlayerChannel channelId="x" id="c3_x" playerId="P3"/>
      <PlayerChannel channelId="y" id="c3_y" playerId="P3"/>
    </PlayerChannels>
  </Metadata>
  <DataFormatSpecifications>
    <DataFormatSpecification startFrame="1" endFrame="2" separator=":">
      <StringRegister name="frameCount"/>
      <SplitRegister separator=";">
        <SplitRegister separator=","><PlayerChannelRef playerChannelId="c1_x"/><PlayerChannelRef playerChannelId="c1_y"/></SplitRegister>
        <SplitRegister separator=","><PlayerChannelRef playerChannelId="c2_x"/><PlayerChannelRef playerChannelId="c2_y"/></SplitRegister>
      </SplitRegister>
      <SplitRegister separator=","><BallChannelRef channelId="x"/><BallChannelRef channelId="y"/></SplitRegister>
    </DataFormatSpecification>
    <DataFormatSpecification startFrame="3" endFrame="3" separator=":">
      <StringRegister name="frameCount"/>
      <SplitRegister separator=";">
        <SplitRegister separator=","><PlayerChannelRef playerChannelId="c1_x"/><PlayerChannelRef playerChannelId="c1_y"/></SplitRegister>
        <SplitRegister separator=","><PlayerChannelRef playerChannelId="c3_x"/><PlayerChannelRef playerChannelId="c3_y"/></SplitRegister>
      </SplitRegister>
      <SplitRegister separator=","><BallChannelRef channelId="x"/><BallChannelRef channelId="y"/></SplitRegister>
    </DataFormatSpecification>
  </DataFormatSpecifications>
</main>
""",
        encoding="utf-8",
    )
    trk_txt.write_text(
        "1:0.05,0.50;0.50,0.50:0.50,0.50\n"
        "2:0.06,0.50;0.52,0.50:NaN,NaN\n"
        "3:0.95,0.50;0.40,0.25:0.40,0.25\n",
        encoding="utf-8",
    )
    ev_json.write_text(
        json.dumps(
            {
                "data": [
                    {
                        "index": 1,
                        "team": {"id": "TB", "name": "Team B"},
                        "type": {"name": "PASS", "id": 1},
                        "subtypes": {"name": "KICK OFF"},
                        "period": 1,
                        "start": {"frame": 1, "time": 0.04, "x": 0.50, "y": 0.50},
                        "end": {"frame": 2, "time": 0.08, "x": 0.52, "y": 0.50},
                        "from": {"id": "P2", "name": "Out B"},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    game = MetricaGameFiles(
        "Sample_Game_T3",
        "fifa_epts",
        gdir,
        metadata_xml=meta_xml,
        tracking_txt=trk_txt,
        events_json=ev_json,
    )
    out_dir = tmp_path / "norm"
    rep = normalize_game(game, out_dir, compress=False)
    assert rep["distinct_entity_counts"] == {"ball": 1, "goalkeeper": 1, "player": 2}
    p2_rows = list(iter_csv_rows(rep["outputs"]["tracking_by_period"]["2"]))
    # Substitution P2 -> P3 in frame 3 verified
    assert any("P3" in r["entity_id"] for r in p2_rows)
    assert not any("P2" in r["entity_id"] for r in p2_rows)
    assert validate_tracking_file(rep["outputs"]["tracking_by_period"]["1"])["passed"] is True
    assert validate_match_events(out_dir / "metrica" / "Sample_Game_T3")["passed"] is True


def test_cross_dataset_schema_consistency(tmp_path: Path):
    dfl_dir = tmp_path / "dfl_src"
    dfl_dir.mkdir()
    dfl_mf = _build_dfl_fixture(dfl_dir)
    out = tmp_path / "norm"
    dfl_rep = normalize_match(dfl_mf, out, compress=False)

    # Also build a minimal Metrica game and verify identical schemas across both datasets
    mdir = tmp_path / "Sample_Game_Cross"
    mdir.mkdir()
    h = mdir / "Sample_Game_Cross_RawTrackingData_Home_Team.csv"
    a = mdir / "Sample_Game_Cross_RawTrackingData_Away_Team.csv"
    e = mdir / "Sample_Game_Cross_RawEventsData.csv"
    h.write_text(",,,Home,,,\n,,,1,,,\nPeriod,Frame,Time [s],Player1,,Ball,\n1,1,0.04,0.2,0.5,0.5,0.5\n", encoding="utf-8")
    a.write_text(",,,Away,,,\n,,,15,,,\nPeriod,Frame,Time [s],Player15,,Ball,\n1,1,0.04,0.8,0.5,0.5,0.5\n", encoding="utf-8")
    e.write_text("Team,Type,Subtype,Period,Start Frame,Start Time [s],End Frame,End Time [s],From,To,Start X,Start Y,End X,End Y\nHome,PASS,,1,1,0.04,1,0.04,Player1,,0.2,0.5,0.5,0.5\n", encoding="utf-8")
    m_rep = normalize_game(MetricaGameFiles("Sample_Game_Cross", "standard_csv", mdir, home_csv=h, away_csv=a, events_csv=e), out, compress=False)

    dfl_trk_hdr = tuple(next(iter_csv_rows(dfl_rep["outputs"]["tracking_by_period"]["1"])).keys())
    met_trk_hdr = tuple(next(iter_csv_rows(m_rep["outputs"]["tracking_by_period"]["1"])).keys())
    dfl_ev_hdr = tuple(next(iter_csv_rows(dfl_rep["outputs"]["events"])).keys())
    met_ev_hdr = tuple(next(iter_csv_rows(m_rep["outputs"]["events"])).keys())

    assert dfl_trk_hdr == met_trk_hdr == TRACKING_FIELDS
    assert dfl_ev_hdr == met_ev_hdr == EVENT_FIELDS
    for et in set(dfl_rep["distinct_entity_counts"]) | set(m_rep["distinct_entity_counts"]):
        assert et in VALID_ENTITY_TYPES


def test_gitignore_blocks_external_datasets():
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "data/" in gitignore
    tracked = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "ls-files", "data/external"],
        text=True,
    ).strip()
    assert tracked == ""
