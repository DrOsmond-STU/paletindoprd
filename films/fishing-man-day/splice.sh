#!/bin/bash
# Splice re-rendered stretches into an earlier picture, then encode the review copy with sound.
# usage: ./splice.sh OLD_SILENT.mp4 OUT.mp4   (expects out/seg_a.mp4 = 248-280 s, out/seg_b.mp4 = 375-455 s)
set -e
OLD=$1; OUT=$2; F=24
a0=$((248*F)); a1=$((280*F)); b0=$((375*F)); b1=$((455*F)); end=$((600*F))
ffmpeg -v error -y -i "$OLD" -i out/seg_a.mp4 -i out/seg_b.mp4 -filter_complex \
"[0:v]trim=start_frame=0:end_frame=$a0,setpts=PTS-STARTPTS[p0];\
[0:v]trim=start_frame=$a1:end_frame=$b0,setpts=PTS-STARTPTS[p1];\
[0:v]trim=start_frame=$b1:end_frame=$end,setpts=PTS-STARTPTS[p2];\
[1:v]setpts=PTS-STARTPTS[sa];[2:v]setpts=PTS-STARTPTS[sb];\
[p0][sa][p1][sb][p2]concat=n=5:v=1:a=0[v]" -map "[v]" -r $F \
  -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p out/picture_v2_silent.mp4
./encode.sh out/picture_v2_silent.mp4 "$OUT"
