#!/bin/bash
# Two-pass encode of a silent picture plus score.wav into a shareable file under 100 MB.
# usage: ./encode.sh PICTURE_SILENT.mp4 OUT.mp4 [VIDEO_KBPS]
set -e
IN=$1; OUT=$2; KB=${3:-1000}
LOG=$(mktemp -d)/pass
ffmpeg -v error -y -i "$IN" -c:v libx264 -preset slow -b:v ${KB}k -pass 1 -passlogfile "$LOG" -an -f null /dev/null
ffmpeg -v error -y -i "$IN" -i score.wav -map 0:v -map 1:a -c:v libx264 -preset slow -b:v ${KB}k -pass 2 \
  -passlogfile "$LOG" -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
  -c:a aac -b:a 128k -movflags +faststart -shortest "$OUT"
rm -rf "$(dirname "$LOG")"
