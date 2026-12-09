# SoccerNet dataset status

Checked: 2026-12-09.

## Official API and dataset identifiers

The current `SoccerNet/sn-tracking` README still documents `SoccerNetDownloader.downloadDataTask(task="tracking", split=["train", "test", "challenge"])`. It also lists `tracking-2023` with train/test/challenge. The repository's original `task="tracking", split=["test"]` request is syntactically supported by the current documented API.

SoccerNet's official data page says migrated datasets are downloaded from Hugging Face by the SoccerNet package by default. The current organization describes the public `SN-Tracking-2023` dataset as annotation/development-kit data. The separate `SoccerNet-Tracking-RAW-Video` dataset contains raw single-camera tracking footage and is gated: the dataset page requires an access request and a personalized NDA. Its listed archive is `single_camera_games_public.zip` (about 88.7 GB). No access request or NDA acceptance was recorded on this machine, and no Hugging Face token was found locally.

The public tracking 2023 dataset page reports 79,924 rows, 23.6 GB total size, and split archives including `test.zip` (8,711,601,474 bytes), `train.zip` (9,575,523,385 bytes), and `challenge2023.zip` (5,311,510,942 bytes). These are substantially different from the gated raw-video archive. SNMOT-116 and SNMOT-193 availability in the public test archive must be confirmed from its contents; the names are not established just from the dataset card.

## Local status

- Download destination requested by the project: `data/raw_videos/`
- No completed dataset archive or extracted video/annotation files are present. Three targeted official downloader attempts were made for `tracking/test`; none completed. The first two left retained incomplete Hugging Face cache chunks of 3,064,032,465 and 1,992,294,400 bytes, respectively; the third created a zero-byte incomplete chunk and was stopped after no transfer progress. These chunks are not usable as a dataset and were not included in Git.
- The remote public test archive is listed as 8,711,601,474 bytes; no archive checksum, ZIP structure, sequence list, SNMOT-116/SNMOT-193 content, or annotations could be verified locally. Free disk space was ample (over 570 GiB) when attempting the download; transfer completion, rather than capacity, was the blocker.
- The downloader source accepts the original `task="tracking", split=["test"]` call and resolves it to `SN-Tracking-2023/test.zip`. Access to this public annotation/dev-kit archive is distinct from the gated raw single-camera videos. No gated access was attempted without approved credentials.
- No HF token file was present at `%USERPROFILE%\.cache\huggingface\token`.
- Do not interpret a public annotation archive as access to the gated raw single-camera videos.
- The environment setup and downloader execution outcomes, including any files received, are recorded below after the targeted API attempts.

## Safe access commands

After installing the environment, the project downloader supports a test-only request:

```powershell
.\.venv\Scripts\python.exe scripts\download_soccernet.py --task tracking --split test
```

The public 2023 test split can be requested as:

```powershell
.\.venv\Scripts\python.exe scripts\download_soccernet.py --task tracking-2023 --split test
```

For the gated raw videos, request access on the official [SoccerNet Tracking Raw Video page](https://huggingface.co/datasets/SoccerNet/SoccerNet-Tracking-RAW-Video), accept the NDA there, then use `hf auth login`. No access restrictions are bypassed by this project.

## Sources

- [SoccerNet official data and access instructions](https://www.soccer-net.org/data)
- [SoccerNet/sn-tracking downloader documentation](https://github.com/SoccerNet/sn-tracking)
- [Public SN-Tracking-2023 dataset](https://huggingface.co/datasets/SoccerNet/SN-Tracking-2023)
- [Gated raw tracking video page](https://huggingface.co/datasets/SoccerNet/SoccerNet-Tracking-RAW-Video)
