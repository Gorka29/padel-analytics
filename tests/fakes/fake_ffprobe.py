#!/usr/bin/env python3
"""Doble de ffprobe para probar RTSP sin red (T-032)."""

import json
import os
import sys

log = os.environ.get("FAKE_FFMPEG_ARGV_LOG")
if log:
    with open(log + ".ffprobe", "w") as f:
        json.dump(sys.argv[1:], f)
print(json.dumps({"streams": [{
    "codec_name": "h264", "width": 320, "height": 180,
    "r_frame_rate": "90000/1", "avg_frame_rate": "25/1",
}]}))
