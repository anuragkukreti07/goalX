# Real homography and camera calibration evaluation

## Existing goalX path

`project_tracks.py` applies image-to-canvas homographies and supports a static
matrix or frame-indexed matrices. The checked-in pipeline also includes
automatic template matching and temporal smoothing. `smooth_homography.py`
averages matrix coefficients directly, which is a heuristic and can change
projective geometry in ways not captured by its condition-number report.
No homography calibration artifact was found in the checked-in files or current
local `data/` tree. The calibration code can be reviewed, but a production H
cannot be run against these samples until its calibration artifact is supplied.

## Evaluation design

Use the dataset reference image-to-pitch correspondences to estimate or load a
homography, transform held-out ground-plane points, and report median, mean,
95th-percentile and maximum metric error per frame. Compare static and
frame-dependent estimates against identical held-out correspondences. Group
error by pan/zoom and image region. For SoccerTrack, camera intrinsics,
distortion maps and 65 annotated pitch keypoints are listed in the public card,
but files could not be downloaded due to access control. The acquired SoccerNet
GSR sequence contains one set of named pitch-line polylines for each of its
750 frames; those labels are retained by the loader. No pitch-line-to-canonical
coordinate matcher or local goalX calibration artifact was available to run a
valid comparison, so no empirical error is claimed.

A planar homography is appropriate for points on the pitch plane under a
pinhole camera, including camera pan/tilt/zoom when recalibrated per frame. A
single fixed homography becomes invalid as the camera pose or focal length
changes. Lens distortion should be corrected before projection. Elevated body
keypoints do not lie on the ground plane; use foot/ground-contact points. A
calibrated PTZ/pinhole model is useful when camera parameters are available,
but must still map ground-plane contacts for tactical coordinates.

`research/real_data/calibration/homography_eval.py` accepts per-frame reference
image-to-pitch contact correspondences, fits a deterministic static estimate
on four fifths of points and reports held-out errors in metres. It can compare
that estimate with a supplied static or frame-dependent homography and a goalX
canvas homography (converted back from pixels using 10 px/m). It cannot produce
a valid report from pitch-line labels alone unless those line points are paired
with their known field coordinates.

No production calibration code has been changed. A dataset calibration sample
and matching image frames are now available, but no real-data projection error
is reported until named pitch-line points are paired with canonical field
coordinates and compared with a goalX calibration artifact.
