# Dataset manifest

All downloaded content belongs under `data/external/` (ignored by Git). No
provider tracking exports are permitted as experiment inputs.

| Dataset | Version | Requested sample | Access / acquisition state |
|---|---|---|---|
| SoccerTrack v2 | v1.2, repository revision `325bd4c57ee8e135ab652f3921d274526ada496b` | M2 / match `117093`, validation, first half: panorama, GSR, intrinsics, homography, pitch keypoints, distortion maps and padding metadata | Account is authenticated, but file access returned gated-repository HTTP 403. No SoccerTrack payload downloaded. |
| SoccerNet GSR 2024 | validation archive; inspected sequence annotation v1.3 | Full validation archive plus sequence `SNGS-021` labels and 15 actual frames sampled from its first 3 seconds | Full archive acquired; exact byte size and Hub LFS SHA-256 verified. No other split downloaded. |

SoccerNet sample artifacts outside Git:

| File | Bytes | SHA-256 / verification |
|---|---:|---|
| `data/external/soccernet-gsr-2024/SNGS-021-Labels-GameState.json` | 11,889,051 | SHA-256 `233a8cd99676695591060ea7f85e9720f526ed025bdcb6f58382bf3558dff0ed`; JSON parsed successfully |
| `data/external/soccernet-gsr-2024/validation_sample.zip` | 4,422,118 | CRC verified; SHA-256 `fa301d2604643bfea0053e7c693e6982e0008593f61ba3993908ccfb4fa7177c` |
| `data/external/soccernet-gsr-2024/validation-sample.mp4` | 2,543,070 | SHA-256 `984d515b488507668812651be39389101f44f81d3c2dfc0685de72b8f3653be8`; generated from 15 actual JPEG frames |
| `data/external/soccernet-gsr-2024/valid.zip` | 11,169,497,921 | Exact size; SHA-256 `d60e517e0bfbce83d46a2805842d73bc98bbb65e84ba76be7b55af9bb3047a50` matches Hub LFS metadata |

The sample archive contains the first, sixth, eleventh, …, seventy-first frame
of `SNGS-021` (`000001.jpg` through `000071.jpg`), totaling 15 frames at 5 fps
from the 25 fps validation sequence. The downloaded full archive has remote
metadata size `11,169,497,921` bytes. The Hub LFS SHA-256 is the checksum used
for local verification.

SoccerTrack is published as CC BY 4.0. The Hugging Face SoccerNet GSR
repository declares GPL-3.0. The official SoccerNet implementation pins Python
3.9 and PyTorch 1.13.1, so it is incompatible with the existing Python 3.12
environment without a separate legacy environment.

The public SoccerTrack metadata API reports these requested M2 file sizes:

| File | Bytes |
|---|---:|
| `videos/117093/117093_panorama_1st_half.mp4` | 3,346,094,631 |
| `gsr/117093/117093_1st.json` | 2,712,752,520 |
| `raw/117093/117093_camera_intrinsics.npz` | 1,996 |
| `raw/117093/117093_homography.npy` | 200 |
| `raw/117093/117093_keypoints.json` | 3,852 |
| `raw/117093/117093_mapx.npy` | 17,694,848 |
| `raw/117093/117093_mapy.npy` | 8,847,488 |
| `raw/117093/117093_padding_info.csv` | 154 |

An initial Xet download eventually completed in the background while the
sample was fetched by ranges. The local full archive matches the Hub metadata
size and LFS SHA-256. The selected one-sequence ZIP was separately checked by
ZIP CRC and SHA-256. The downloader and verifier are in
`research/real_data/loaders/download_hf.py`,
`research/real_data/loaders/remote_zip_sample.py`, and
`research/real_data/evaluation/verify_file.py`.

The SoccerTrack metadata sizes above are not evidence of local acquisition. No
`raw/117093` provider-side tracking or event export is requested or consumed.
A pre-existing SoccerNet Tracking archive in `data/raw_videos/tracking/`
predates this work and was not accessed or modified.
