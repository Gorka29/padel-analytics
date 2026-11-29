#!/usr/bin/env python3
"""Indicios en el CÓDIGO (.py, sin comentarios de README) de cada funcionalidad objetivo.

Un indicio no es una verificación: sólo dice dónde leer. Uso:
  python3 -I scripts/research/capability_signals.py <dir_clones> > research/inventory/capability_signals.json
"""
import json
import re
import sys
from pathlib import Path

FEATURES = {
    "F01_player_detection": r"person|player.*detect|detect.*player",
    "F02_persistent_ids": r"track_id|reid|re_id|ReID|botsort|bytetrack|consolidat",
    "F03_teams": r"\bteam\b|team_id|pair",
    "F04_side_change": r"side.?change|change.?side|swap.?side|cambio.?de.?lado",
    "F05_court_calibration": r"calibrat|keypoint.*court|court.*keypoint",
    "F06_homography": r"findHomography|homograph",
    "F07_distance": r"distance.*(travel|cover|run)|total_distance|distancia",
    "F08_player_speed": r"player.*(speed|velocity)|(speed|velocity).*player",
    "F09_heatmap": r"heatmap|heat_map",
    "F10_tactical_position": r"formation|tactic|net.?zone|positioning",
    "F11_ball_detection": r"ball.*detect|detect.*ball|tracknet",
    "F12_trajectory": r"trajector|parabol|ballistic",
    "F13_bounce": r"bounce|bote",
    "F14_wall_contact": r"wall|glass|cristal|pared",
    "F15_ball_speed": r"ball.*(speed|velocity)|(speed|velocity).*ball",
    "F16_audio_hits": r"librosa|torchaudio|soundfile|onset|audio",
    "F17_pose": r"pose|keypoints",
    "F18_shot_classification": r"bandeja|vibora|volley|smash|forehand|backhand|shot.?type",
    "F19_serve": r"\bserve\b|serve_|saque",
    "F20_point_segmentation": r"rally|point.?segment|point_boundar",
    "F21_dead_time": r"dead.?time|idle|pause",
    "F22_highlights": r"highlight",
    "F23_point_winner": r"winner|won.?point|point.?won",
    "F24_scoreboard": r"score.?board|scoreboard|golden.?point|deuce|tiebreak|tie.?break",
    "F25_realtime_stats": r"websocket|realtime|real_time|live",
    "F26_web_player": r"streamlit|fastapi|flask|react|gradio",
    "F27_rtsp": r"rtsp",
    "F28_recording_storage": r"s3|boto3|upload|storage|record",
}


def py_text(repo: Path) -> str:
    parts = []
    for p in repo.rglob("*.py"):
        if ".git" in p.parts:
            continue
        txt = p.read_text(errors="ignore")
        txt = re.sub(r"(?m)^\s*#.*$", "", txt)  # sin comentarios de línea
        parts.append(txt)
    for p in repo.rglob("*.ts*"):
        if "node_modules" not in p.parts and ".git" not in p.parts:
            parts.append(p.read_text(errors="ignore"))
    return "\n".join(parts)


def main():
    root = Path(sys.argv[1])
    out = {}
    for repo in sorted(d for d in root.iterdir() if (d / ".git").exists()):
        text = py_text(repo)
        out[repo.name] = {f: len(re.findall(rx, text, re.IGNORECASE)) for f, rx in FEATURES.items()}
    json.dump({"schema": "padel-capability-signals/v1", "note": "conteo de coincidencias en "
               "código; indicio, no verificación", "signals": out}, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
