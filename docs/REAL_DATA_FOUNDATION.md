# Real-data foundation

## Scope and acquisition

This branch establishes loaders, coordinate contracts, visualization and
benchmark scaffolding before any model training. No training or fine-tuning was
performed. See [the dataset manifest](DATASET_MANIFEST.md) for verified access
and file state.

SoccerTrack v2's public card documents release v1.2, with match and game-state
frames aligned one-to-one to decoded video frames and timestamps measured in
milliseconds from the first decoded frame. Its format documentation declares
25 fps and says image frame zero is the first decoded video frame. M2 is
validation match `117093`. The account has a cached authenticated Hub
credential, but the gated file endpoint denies this account. Metadata
inspection did not grant access. No attempt was made to accept terms or
circumvent the gate.

The live v2 format guide explicitly warns that released GSR files diverge from
its flat-record schema. It says the shipped file is a COCO-style object with
`info`, `images`, `annotations` and `categories`; person identity/role/team/
jersey are nested in `attributes`; pitch contacts are in
`bbox_pitch.x_bottom_middle` and `.y_bottom_middle`; and `bbox_image` is an
object. It also reports pitch-only annotation records and notes that image
boxes may be omitted for entities derived from pitch-plane labels. There is no
explicit per-person visibility field in the documented shipped structure.
Therefore the data may provide positions derived from full-pitch annotations,
but coverage of all athletes and referees, including genuinely off-camera
people, is unverified until the actual M2 file can be inspected.

There is a documented axis-direction discrepancy: the Hugging Face card says
positive y points toward the near touchline; the GitHub format guide says
positive y points toward the top of the pitch as seen from the main camera.
Center-origin metres are confirmed, but the sign must be checked against M2
calibration and keypoints before canonicalizing positions. The conversion
helper requires explicit orientation flags and does not infer the sign.

SoccerNet's current official implementation declares GSR labels version 1.3
and states that its task labels the persons represented in a single-camera
video. That does not establish complete ground truth for athletes wholly outside
the camera view. A targeted sequence sample was first fetched by remote byte
range; the complete public validation archive subsequently finished downloading
and its Hub LFS SHA-256 matched. The full 30-second label file for one
validation sequence was acquired and parsed.

The official annotation example uses a COCO-style `info` / `images` /
`annotations` object. Person records identify `track_id`, role, jersey and team
in `attributes`, use `bbox_image` for image boxes, and provide pitch projection
at the lower-middle point of `bbox_pitch`. Separate pitch-line and camera
annotation records are present. Image-level `has_labeled_person`,
`has_labeled_pitch` and `has_labeled_camera` flags describe annotation
availability; these are not off-camera visibility labels.

For validation sequence `SNGS-021` the actual label file is version 1.3,
25 fps, 750 frames, with 1920×1080 JPEG image frames named `000001.jpg` through
`000750.jpg`. Frame 1 has local timestamp 0 seconds; timestamp is
`(frame_number - 1) / 25`. The image list has `is_labeled` and
`has_labeled_person` true for all
750 frames. It contains 13,428 annotation records: 12,678 object records and
750 pitch-line calibration records (no separate `camera` records in this
sequence). Across this 30-second clip there are 20 distinct
`player` track IDs, one `goalkeeper`, two referees, two ball track IDs, and
`left`/`right` team assignments. Every person-object annotation in this clip
has an image bounding box. This is evidence for visible-in-image labels; the
labels do not establish the position of athletes outside the moving camera's
view. The sequence contains only 21 distinct player/goalkeeper IDs, so it does
not establish complete 22-athlete ground truth. `info.visibility` is a
sequence-level field; the person attributes have no per-person visibility
value.

The real-data visualization uses 15 actual JPEG frames from the first three
seconds at 5 fps, overlaid with the corresponding annotation contacts and
identity IDs. See `data/external/soccernet-gsr-2024/validation-sample.mp4`.
The video is an inspection artifact assembled from sampled source frames, not a
dataset-provided MP4.

The current official `sn-gamestate` project pins Python `>=3.9,<3.10`,
PyTorch 1.13.1, TrackLab 1.3.24, and older MMCV/MMDetection dependencies. That
stack is not compatible with the existing Python 3.12 / PyTorch 2.11
`.venv312`; a separate Python 3.9 environment and legacy dependency stack
would be required. It was not installed in this session. The repository
identifies TrackLab as its framework and the SoccerNet fork of TrackEval as
the GS-HOTA evaluator. No official inference or GS-HOTA score was run.

## Coordinate contract

SoccerTrack's card specifies a 105 m by 68 m pitch, centre-circle origin,
positive x toward the right half as seen from the main camera, and positive y
toward the near touchline. The card alone does not establish the orientation
relative to goalX's canonical top-left origin. The conversion in
`research/real_data/loaders/coordinates.py` requires explicit axis-direction
choices; those choices must be verified from calibration keypoints before a
dataset adapter emits goalX coordinates. No axis orientation has been guessed.

## Evidence boundaries

SoccerNet's camera labels and visible athletes can support a moving-camera GSR
adapter. Any complete off-screen athlete state must be demonstrated from actual
labels before evaluating occluded players. A pitch-space visibility mask is a
simulation and cannot be described as real broadcast off-screen ground truth.
The benchmark keeps observation rows and ground-truth rows as separate inputs.

## Machine and environment

The existing `.venv312` reports Python 3.12, OpenCV, NumPy, pandas, pytest,
PyTorch `2.11.0+cu128`, and CUDA available. The RTX 5060 is available to
inference/transforms; no inference was run for this foundation. Existing
environment packages were not modified. Disk free before acquisition was about
601 GB.
