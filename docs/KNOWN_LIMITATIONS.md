# Known limitations after the Windows portability pass

- This checkout does not contain the complete end-to-end feature set described in its former README. In particular, frame extraction, pitch map drawing, interactive camera calibration, and `detect_players_full.py` are absent. The PS2 classifiers and analytics are present, but some require outputs from prior stages.
- Actual homography calibration requires human image-to-pitch landmark correspondences. The checked-in `outputs_193/homography_data.npz` is an existing ignored asset and has not been validated against any local match video in this session.
- SoccerNet raw single-camera tracking video is gated by SoccerNet's approval and NDA process. No local Hugging Face token was found. The public 2023 test archive download was attempted three times but did not complete; only incomplete HF cache chunks remain. Its local content and SNMOT-116/SNMOT-193 membership were therefore not verified.
- No custom football detector checkpoint was present. The project uses pretrained `yolov8s.pt` for COCO people and sports-ball classes; this is not a project-specific fine-tuned football model.
- Pixel-to-pitch scale and event thresholds are inherited from the existing source and depend on a suitable pitch map/homography. Results require calibration review before research interpretation.
- The `.venv` made during the session currently uses Python 3.13.14. Python 3.12.10 was installed successfully afterwards; the setup script will select 3.12 for a newly created environment.
- CUDA inference is verified on the RTX 5060 Laptop GPU. Full match pipeline results remain blocked by absent match frames and manual calibration inputs; the successful one-image detector and tracker smoke test is not a match result.
- PS3 xG training, temporal xG LSTM training, and YOLO fine-tuning are explicitly excluded from this migration run.
