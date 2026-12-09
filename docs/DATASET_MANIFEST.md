# Dataset manifest

All downloaded content and normalized outputs belong under `data/external/` (ignored by Git). No provider tracking exports are permitted as broadcast-pipeline experiment inputs.

## Summary of acquisition state

| Dataset | Version / Revision | Scope | Access / acquisition state | License / Attribution |
|---|---|---|---|---|
| **DFL / IDSSE** (`pysport/idsse-data`) | HF revision `a715a38dfbaf5f58e431727c2b78d174101a703c` | 7 complete Bundesliga 1 & 2 matches (2022/23): metadata, events, 25 Hz TRACAB optical tracking | **Acquired & verified locally** under `data/external/dfl-idsse/` (23 files, `2,627,510,941` bytes). All 7 tracking XMLs match remote Hub LFS SHA-256; all 23 files match remote byte sizes. | CC BY 4.0 (DFL / Sportec Solutions; Bassek et al., *Scientific Data* 2025) |
| **Metrica Sports Sample Data** (`metrica-sports/sample-data`) | Git commit `e706dd506b360d69d9d123d5b8026e7294b13996` | 3 full sample matches: `Sample_Game_1` & `Sample_Game_2` (standard CSV) + `Sample_Game_3` (FIFA/EPTS XML+TXT+JSON) | **Acquired & verified locally** under `data/external/metrica-sample-data/` (11 non-Git files, `184,255,854` bytes; local SHA-256 recorded). | No formal OSI license declared in repo; README requests responsible use and public source attribution to Metrica Sports. Do not redistribute. |
| **SoccerNet GSR 2024** | Validation archive; inspected `SNGS-021` annotation v1.3 | Full validation archive plus `SNGS-021` labels and 15 sampled frames | **Pre-existing, re-verified intact** under `data/external/soccernet-gsr-2024/`. | GPL-3.0 (HF GSR repo); raw SoccerNet tracking videos remain NDA-gated and untouched. |
| **SoccerTrack v2** | v1.2, repo revision `325bd4c57ee8e135ab652f3921d274526ada496b` | M2 / match `117093` (gated) | **Out of scope / gated (HTTP 403).** Zero payload files downloaded; untouched on `feat/offscreen-research`. | CC BY 4.0 (gated HF agreement; not bypassed). |

---

## Reconciliation note (Week 0 audit)

On `feat/offscreen-research`, local verification confirmed `data/external/soccernet-gsr-2024/valid.zip` exists on disk at exact byte size `11,169,497,921`, matching both this manifest and the prior Hub LFS SHA-256 record (`d60e517e0bfbce83d46a2805842d73bc98bbb65e84ba76be7b55af9bb3047a50`). The stale sentence in `research/real_data/README.md` stating that `valid.zip` was not downloaded was corrected accordingly without re-hashing the 11.17 GB archive unnecessarily. All existing SoccerNet sample outputs (`SNGS-021-Labels-GameState.json`, `validation_sample.zip`, `validation-sample.mp4`, `annotation-dropout-results.json`, and `normalized/SNGS-021.*`) remain intact and unmodified.

---

## DFL / IDSSE (`data/external/dfl-idsse/`)

- **Primary mirror:** https://huggingface.co/datasets/pysport/idsse-data (revision `a715a38dfbaf5f58e431727c2b78d174101a703c`)
- **Original Figshare DOI:** https://doi.org/10.6084/m9.figshare.28196177
- **Paper DOI:** https://doi.org/10.1038/s41597-025-04505-y (Bassek et al., *Scientific Data* 12, 195, 2025)
- **License:** CC BY 4.0 (Deutsche Fußball Liga / Sportec Solutions)
- **Dataset-card mismatch documented:** The Hugging Face README line 39 lists `J03WPY, J03WMX, J03WN1, J03WOH, J03WOY, J03WPF, J03WQF`, whereas the actual files in the repository are **`J03WMX`, `J03WN1`, `J03WOH`, `J03WOY`, `J03WPY`, `J03WQQ`, and `J03WR9`** (`J03WQQ` and `J03WR9` instead of `J03WPF` and `J03WQF`).
- **Optional source-native ball attributes provided (DFL only):** All `1,002,644` DFL ball frames across the 7 matches provide native `Z` (unit unspecified in authoritative source docs; observed range `0.000–26.810`), `BallStatus` (`"1"` active / `"0"` inactive per Bassek et al., 2025), and `BallPossession` (`"1"` home / `"2"` away per Bassek et al., 2025). These are preserved in canonical tracking schema v1.2 (`z_native`, `ball_status`, `ball_possession`); Metrica and SoccerNet do not provide these fields and emit `null`.

### Verified DFL/IDSSE files (23 files, `2,627,510,941` bytes)

| Relative Path | Bytes | Verification Status | SHA-256 (Local; matches Hub LFS where noted) |
|---|---:|---|---|
| `DFL_04_03_positions_raw_observed_DFL-COM-000001_DFL-MAT-J03WMX.xml` | 418,524,833 | `verified_lfs_sha256` | `d3dd92e509421a6466acb0a083c009035f1751bc5fd9ef42ffa8f20d01cf7d49` |
| `DFL_04_03_positions_raw_observed_DFL-COM-000001_DFL-MAT-J03WN1.xml` | 391,722,803 | `verified_lfs_sha256` | `56ef948961a18e150dba0b7b16869d0008ff66f3050a0c355d31fa5b8ec2fcec` |
| `DFL_04_03_positions_raw_observed_DFL-COM-000002_DFL-MAT-J03WOH.xml` | 348,945,715 | `verified_lfs_sha256` | `ec4dcf30200aad694dea263d5289485fcd0ca42badddaeb7c81f5cd5a4229d4f` |
| `DFL_04_03_positions_raw_observed_DFL-COM-000002_DFL-MAT-J03WOY.xml` | 362,567,859 | `verified_lfs_sha256` | `a228ef0e676d009cefff1580fcb721b53f598454eb120ec347e0a628a3a4646b` |
| `DFL_04_03_positions_raw_observed_DFL-COM-000002_DFL-MAT-J03WPY.xml` | 371,688,499 | `verified_lfs_sha256` | `845202c29ad93d696653436da426a7cdaefb848298e07b7343de6529581671e1` |
| `DFL_04_03_positions_raw_observed_DFL-COM-000002_DFL-MAT-J03WQQ.xml` | 356,219,423 | `verified_lfs_sha256` | `cbefcb0bd7f39f3b94ee69a7bc97aac0f936425062c1cc1b144733df36804d6f` |
| `DFL_04_03_positions_raw_observed_DFL-COM-000002_DFL-MAT-J03WR9.xml` | 372,934,140 | `verified_lfs_sha256` | `70b63069189019066fb7e3d9db891122edfe787f3a43ba522ebe45ed89ea0269` |
| `DFL_03_02_events_raw_DFL-COM-000001_DFL-MAT-J03WMX.xml` | 776,578 | `verified_size_local_sha256` | `6f9741ea62e9dee35b604942e1dad2ac0a4dc3fce14ef2f3858aa12b74dafe00` |
| `DFL_03_02_events_raw_DFL-COM-000001_DFL-MAT-J03WN1.xml` | 612,114 | `verified_size_local_sha256` | `d7fa1d4445e3215eb79ec62fabefa4779b4974e496195c2fdc25624c375a9b9b` |
| `DFL_03_02_events_raw_DFL-COM-000002_DFL-MAT-J03WOH.xml` | 635,747 | `verified_size_local_sha256` | `abc27e3268e6126fb3e6e90bff5cca8d4586a5e0cefe9bd59bf32871e89d8544` |
| `DFL_03_02_events_raw_DFL-COM-000002_DFL-MAT-J03WOY.xml` | 683,018 | `verified_size_local_sha256` | `dbb014df1b80d5c99b7fb806a278432c445a5fdd99f59d379d601f20eaf7e142` |
| `DFL_03_02_events_raw_DFL-COM-000002_DFL-MAT-J03WPY.xml` | 698,898 | `verified_size_local_sha256` | `e440a3adf9a38d3e4ce4289343a59a3b5f76018a78e97c765114f7817591fb3c` |
| `DFL_03_02_events_raw_DFL-COM-000002_DFL-MAT-J03WQQ.xml` | 732,186 | `verified_size_local_sha256` | `b79ccc1ee3de5ba662546a9a21304784642d00a791ccc1175550eaa463ea0074` |
| `DFL_03_02_events_raw_DFL-COM-000002_DFL-MAT-J03WR9.xml` | 681,050 | `verified_size_local_sha256` | `31735a2d7b9008c44cae9b6ac43ab38ddeaa435d0416265ec0ebfebf53b3c982` |
| `DFL_02_01_matchinformation_DFL-COM-000001_DFL-MAT-J03WMX.xml` | 11,930 | `verified_size_local_sha256` | `a884728647a564cf8b20e5223a1d04a5da6f6725e1e506c8651505327c197ba9` |
| `DFL_02_01_matchinformation_DFL-COM-000001_DFL-MAT-J03WN1.xml` | 11,722 | `verified_size_local_sha256` | `5490286436c86e6f80a538d2b1b379d0efd016e0defcaf594bc59d9ef5079f4c` |
| `DFL_02_01_matchinformation_DFL-COM-000002_DFL-MAT-J03WOH.xml` | 11,745 | `verified_size_local_sha256` | `f23b3ee13b988b1ff9a0bce438c416dac47e71355bbc7ee1dab21aaf3e33c18c` |
| `DFL_02_01_matchinformation_DFL-COM-000002_DFL-MAT-J03WOY.xml` | 11,952 | `verified_size_local_sha256` | `4c497fac683eee8292901c18ca02c0be1d9609d0b9d4bd8aa092c61f9e0b19e9` |
| `DFL_02_01_matchinformation_DFL-COM-000002_DFL-MAT-J03WPY.xml` | 11,922 | `verified_size_local_sha256` | `566dd5e4c86e124ab90fcdba51100881f0436e22afa71832945a451a2d95a420` |
| `DFL_02_01_matchinformation_DFL-COM-000002_DFL-MAT-J03WQQ.xml` | 11,932 | `verified_size_local_sha256` | `e976aa0c5dba862cfa898ea57ec226efce9d1bc04b23b8d775908db86aa6fa41` |
| `DFL_02_01_matchinformation_DFL-COM-000002_DFL-MAT-J03WR9.xml` | 11,823 | `verified_size_local_sha256` | `429b584e89df3e3e8b81f4bd0d004b38bd0b4298bb390b8fb43efccb60963e01` |
| `.gitattributes` | 3,225 | `verified_size_local_sha256` | `47a51fc423d13260af988435358332efdbbc9f9960edd2c584815eb72805c83f` |
| `README.md` | 1,827 | `verified_size_local_sha256` | `eae2a73033a1d73ceb250ab90e826a57421cb90bf7b70810f8f5ce30cebfd6b0` |

Note: Non-LFS XML/metadata files on Hugging Face expose Git blob SHA-1 rather than SHA-256; those were verified by exact remote byte size plus local streaming SHA-256 recorded in `data/external/normalized/verification/acquisition_checksums.json`.

---

## Metrica Sports Sample Data (`data/external/metrica-sample-data/`)

- **Official source:** https://github.com/metrica-sports/sample-data
- **Shallow-cloned commit:** `e706dd506b360d69d9d123d5b8026e7294b13996` (`Added Sample Game 3`)
- **Legal & attribution:** The repository does not declare a standard OSI license. Its `README.md` states: *"Please be responsible with the use of this data. If you use it for anything public, please acknowledge the source."* Files remain Git-ignored and are not redistributed.
- **Games & formats discovered:**
  - `Sample_Game_1`: Metrica standard CSV (`RawTrackingData_Home_Team.csv`, `RawTrackingData_Away_Team.csv`, `RawEventsData.csv`).
  - `Sample_Game_2`: Metrica standard CSV (`RawTrackingData_Home_Team.csv`, `RawTrackingData_Away_Team.csv`, `RawEventsData.csv`).
  - `Sample_Game_3`: FIFA/EPTS format (`Sample_Game_3_metadata.xml`, `Sample_Game_3_tracking.txt`, `Sample_Game_3_events.json`). Fully supported by `research/real_data/loaders/metrica.py`.

### Verified Metrica files (11 files, `184,255,854` bytes)

| Relative Path | Bytes | Local SHA-256 |
|---|---:|---|
| `data/Sample_Game_1/Sample_Game_1_RawEventsData.csv` | 141,192 | `803f312a07572912b9ca2dc9482d31a75e573eae825773253b4ca9472e7760c0` |
| `data/Sample_Game_1/Sample_Game_1_RawTrackingData_Away_Team.csv` | 32,927,082 | `380e1b23affe778a7e1e8480983291798f118f71b1dbcf8f9729c06977669101` |
| `data/Sample_Game_1/Sample_Game_1_RawTrackingData_Home_Team.csv` | 32,927,970 | `ed7289a72d41f280b5316647655b1934575d3506c34e181c343294ceafdcb280` |
| `data/Sample_Game_2/Sample_Game_2_RawEventsData.csv` | 155,833 | `c2296e8e0caf6f5bb832d5ecf9ebb52c13b18815b1fdbbf79a886238a01d6472` |
| `data/Sample_Game_2/Sample_Game_2_RawTrackingData_Away_Team.csv` | 29,768,870 | `f887c6c9227e56c01d1bf62d8d5bc66cdbc1da0c3e9b397c0e9499a0bc6dcb20` |
| `data/Sample_Game_2/Sample_Game_2_RawTrackingData_Home_Team.csv` | 32,031,497 | `92cc3ae1b5ac74530e21a899ab71cf12ee3a58c16592e87add6197f88a042b31` |
| `data/Sample_Game_3/Sample_Game_3_events.json` | 1,826,852 | `ce12d8bf2b8242825e343fe12a06a0731f2d35e0ffb130603ef746f79fbf0b09` |
| `data/Sample_Game_3/Sample_Game_3_metadata.xml` | 83,828 | `0011881426043ff4d404b3445381eafb69086a02d95ac3bcf213a062fae74502` |
| `data/Sample_Game_3/Sample_Game_3_tracking.txt` | 53,586,876 | `bd33b0a6f89d5617275eac373b3fd043247c581759484e8f566f7701d09975c9` |
| `documentation/events-definitions.pdf` | 802,916 | `5afb1ee34931447223ef8b9dc6a30b827fd0ba57ac9b6e2d7125ee87b083a866` |
| `README.md` | 2,938 | `8cc3ac5f70c3920703df1d2f9688434b51fdb4a66c0ea5e2f5df71bc343d296f` |

---

## Pre-existing SoccerNet GSR 2024 artifacts (`data/external/soccernet-gsr-2024/`)

| File | Bytes | SHA-256 / verification |
|---|---:|---|
| `data/external/soccernet-gsr-2024/SNGS-021-Labels-GameState.json` | 11,889,051 | SHA-256 `233a8cd99676695591060ea7f85e9720f526ed025bdcb6f58382bf3558dff0ed`; JSON parsed successfully |
| `data/external/soccernet-gsr-2024/validation_sample.zip` | 4,422,118 | CRC verified; SHA-256 `fa301d2604643bfea0053e7c693e6982e0008593f61ba3993908ccfb4fa7177c` |
| `data/external/soccernet-gsr-2024/validation-sample.mp4` | 2,543,070 | SHA-256 `984d515b488507668812651be39389101f44f81d3c2dfc0685de72b8f3653be8`; generated from 15 actual JPEG frames |
| `data/external/soccernet-gsr-2024/valid.zip` | 11,169,497,921 | Exact size re-verified locally; prior Hub LFS SHA-256 `d60e517e0bfbce83d46a2805842d73bc98bbb65e84ba76be7b55af9bb3047a50` |

---

## Pre-existing SoccerTrack v2 metadata (gated, not acquired)

Public SoccerTrack metadata sizes recorded during Week 0 (`raw/117093` provider tracking/event exports are never requested or consumed; zero payload files exist locally):

| File | Remote Bytes (Not Downloaded) |
|---|---:|
| `videos/117093/117093_panorama_1st_half.mp4` | 3,346,094,631 |
| `gsr/117093/117093_1st.json` | 2,712,752,520 |
| `raw/117093/117093_camera_intrinsics.npz` | 1,996 |
| `raw/117093/117093_homography.npy` | 200 |
| `raw/117093/117093_keypoints.json` | 3,852 |
| `raw/117093/117093_mapx.npy` | 17,694,848 |
| `raw/117093/117093_mapy.npy` | 8,847,488 |
| `raw/117093/117093_padding_info.csv` | 154 |

A pre-existing SoccerNet Tracking archive in `data/raw_videos/tracking/` predates this work and was not accessed or modified.
