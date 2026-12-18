from utils import read_video, save_video
from trackers import Tracker
import cv2
import numpy as np
from team_assigner import TeamAssigner
from player_ball_assigner import PlayerBallAssigner
from camera_movement_estimator import CameraMovementEstimator
from view_transformer import ViewTransformer
from speed_and_distance_estimator import SpeedAndDistance_Estimator

from fastapi import FastAPI
from fastapi.responses import JSONResponse, FileResponse
import json
import os

app = FastAPI()

OUTPUT_JSON_PATH = 'output_videos/output_data.json'
OUTPUT_VIDEO_PATH = 'output_videos/test.avi'

@app.get("/get_players")
def get_players():
    if os.path.exists(OUTPUT_JSON_PATH):
        with open(OUTPUT_JSON_PATH, "r") as f:
            data = json.load(f)
        return JSONResponse(content=data)
    else:
        return JSONResponse(content={"error": "output_data.json not found."}, status_code=404)

@app.get("/get_video")
def get_video():
    if os.path.exists(OUTPUT_VIDEO_PATH):
        return FileResponse(OUTPUT_VIDEO_PATH, media_type="video/x-msvideo", filename="output_video.avi")
    else:
        return JSONResponse(content={"error": "output_video.avi not found."}, status_code=404)

def process_video():
    # Read Video
    video_frames = read_video('input_videos/match4.mp4')

    # Initialize Tracker
    tracker = Tracker('models/best.pt')
    tracks = tracker.get_object_tracks(video_frames,
                                       read_from_stub=True,
                                       stub_path='stubs/track_stubs.pkl')
    tracker.add_position_to_tracks(tracks)

    # Camera movement estimation
    camera_movement_estimator = CameraMovementEstimator(video_frames[0])
    camera_movement_per_frame = camera_movement_estimator.get_camera_movement(
        video_frames,
        read_from_stub=True,
        stub_path='stubs/camera_movement_stub.pkl'
    )
    camera_movement_estimator.add_adjust_positions_to_tracks(tracks, camera_movement_per_frame)

    # View transformer
    view_transformer = ViewTransformer()
    view_transformer.add_transformed_position_to_tracks(tracks)

    # Ball interpolation
    tracks["ball"] = tracker.interpolate_ball_positions(tracks["ball"])

    # Speed and distance
    speed_and_distance_estimator = SpeedAndDistance_Estimator()
    speed_and_distance_estimator.add_speed_and_distance_to_tracks(tracks)

    # Team assignment
    team_assigner = TeamAssigner()
    team_assigner.assign_team_color(video_frames[0], tracks['players'][0])

    for frame_num, player_track in enumerate(tracks['players']):
        for player_id, track in player_track.items():
            team = team_assigner.get_player_team(video_frames[frame_num], track['bbox'], player_id)
            tracks['players'][frame_num][player_id]['team'] = team
            tracks['players'][frame_num][player_id]['team_color'] = team_assigner.team_colors[team]

    # Ball possession
    player_assigner = PlayerBallAssigner()
    team_ball_control = []
    for frame_num, player_track in enumerate(tracks['players']):
        ball_bbox = tracks['ball'][frame_num][1]['bbox']
        assigned_player = player_assigner.assign_ball_to_player(player_track, ball_bbox)

        if assigned_player != -1:
            tracks['players'][frame_num][assigned_player]['has_ball'] = True
            team_ball_control.append(tracks['players'][frame_num][assigned_player]['team'])
        else:
            team_ball_control.append(team_ball_control[-1] if team_ball_control else None)

    team_ball_control = np.array(team_ball_control)
    # Count how many frames each team had the ball
    from collections import Counter

    # Filter out None values
    filtered_ball_control = [team for team in team_ball_control if team is not None]
    ball_control_counts = Counter(filtered_ball_control)

    #   Get the team with the most possession
    most_possession_team = None
    if ball_control_counts:
        most_possession_team = ball_control_counts.most_common(1)[0][0]
        print(f"Team with the most possession: Team {most_possession_team}")
    else:
        print("No ball possession data available.")

    # Draw annotations
    output_video_frames = tracker.draw_annotations(video_frames, tracks, team_ball_control)
    output_video_frames = camera_movement_estimator.draw_camera_movement(output_video_frames, camera_movement_per_frame)
    speed_and_distance_estimator.draw_speed_and_distance(output_video_frames, tracks)

    # Save video
    save_video(output_video_frames, OUTPUT_VIDEO_PATH)

    # Save JSON output
    frames_json = []
    for frame_num, player_track in enumerate(tracks['players']):
        frame_data = {
            "temps": frame_num * 0.5,
            "team_with_most_possession": int(most_possession_team) if most_possession_team is not None else None,
            "joueurs": []
            
        }
        for player_id, track in player_track.items():
            pos = track.get('position_adjusted', track.get('position', None))
            if pos is not None:
                frame_data["joueurs"].append({
                    "id": int(player_id),
                    "x": int(pos[0]),
                    "y": int(pos[1]),
                    "team": int(track.get('team')) if track.get('team') is not None else None
                })
        frames_json.append(frame_data)

    with open(OUTPUT_JSON_PATH, 'w') as f:
        json.dump({"frames": frames_json}, f, indent=2)

if __name__ == '__main__':
    process_video()
