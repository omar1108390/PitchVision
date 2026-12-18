# PitchVision

Football match analysis from broadcast video: detects and tracks players, referees and the
ball, assigns players to teams, measures ball possession, player speed and distance covered,
and serves the results through a small REST API.

![Annotated match frame](output_videos/screenshot.png)

## What it does

| Step | Technique | Module |
|---|---|---|
| Detection | Fine-tuned YOLO model (players, goalkeepers, referees, ball) | `trackers/` |
| Tracking | ByteTrack (supervision) + ball position interpolation | `trackers/` |
| Team assignment | K-means on shirt colours (top half of each player box) | `team_assigner/` |
| Ball possession | Nearest player to the ball, per frame and per team | `player_ball_assigner/` |
| Camera motion | Optical flow (Lucas-Kanade) on pitch features | `camera_movement_estimator/` |
| Pixels to metres | Perspective transform of the pitch area | `view_transformer/` |
| Speed and distance | Per-player km/h and metres covered | `speed_and_distance_estimator/` |
| API and export | FastAPI endpoints + per-frame JSON (player positions, teams, possession) | `main.py` |

## Run it

```bash
pip install -r requirements.txt
```

1. Put the trained model at `models/best.pt` and a match video in `input_videos/`
   (both are too large for Git; see the links below).
2. Process the video, which writes `output_videos/test.avi` and `output_videos/output_data.json`:

   ```bash
   python main.py
   ```

3. Serve the results:

   ```bash
   uvicorn main:app --reload
   ```

   - `GET /get_players`: per-frame player positions, team and the team with most possession
   - `GET /get_video`: the annotated output video

`stubs/` holds cached tracking and camera-motion results, so the pipeline can be re-run
without running the model again.

## Model and sample video

- Trained YOLO weights: [best.pt](https://drive.google.com/file/d/1DC2kCygbBWUKheQ_9cFziCsYVSRw6axK/view?usp=sharing)
- Sample input video: [08fd33_4.mp4](https://drive.google.com/file/d/1t6agoqggZKx6thamUuPAIdN_1zR9v9S_/view?usp=sharing)

## Credits

The detection, tracking, team assignment, camera motion and speed estimation pipeline is
based on Abdullah Tarek's [football_analysis](https://github.com/abdullahtarek/football_analysis)
tutorial. On top of it, this project adds the FastAPI service, the per-frame JSON export used by
a front-end, the overall possession summary, and support for additional match videos.
