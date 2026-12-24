#!/usr/bin/env python3
"""Doble de ffmpeg: N fotogramas rawvideo 320x180x3 donde el fotograma k vale k (T-032)."""

import json
import os
import sys

log = os.environ.get("FAKE_FFMPEG_ARGV_LOG")
if log:
    with open(log + ".ffmpeg", "w") as f:
        json.dump(sys.argv[1:], f)
if os.environ.get("FAKE_FFMPEG_FAIL"):
    sys.stderr.write("Connection refused\n")
    sys.exit(1)
for k in range(int(os.environ.get("FAKE_FFMPEG_FRAMES", "10"))):
    sys.stdout.buffer.write(bytes([k]) * (320 * 180 * 3))
if os.environ.get("FAKE_FFMPEG_PARTIAL"):  # medio fotograma más tras los N (T-030)
    sys.stdout.buffer.write(bytes(320 * 180 * 3 // 2))
sys.stdout.buffer.flush()
