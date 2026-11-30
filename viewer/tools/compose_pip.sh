#!/usr/bin/env bash
# Overlay on-board camera footage as a picture-in-picture on a rendered replay.
#
#   viewer/tools/compose_pip.sh REPLAY.mp4 CAMERA.mp4 DELAY_S OUT.mp4 [WIDTH] [X] [Y]
#
# DELAY_S: time in the replay video at which the camera clip starts (the length of any title
# card before the synced shot).  The clip start in log time comes from
# mini2sim.viz.video_sync.locate_clip; the replay storyboard must start at that time.
set -euo pipefail
REPLAY=$1 CAM=$2 DELAY=$3 OUT=$4 W=${5:-672} X=${6:-16} Y=${7:-118}
FONT=$(fc-match -f '%{file}' 'Inter:medium' 2>/dev/null || true)
LABEL="drawtext=text='On-board camera':x=12:y=10:fontsize=20:fontcolor=white:box=1:boxcolor=0x10161bCC:boxborderw=6"
[ -n "$FONT" ] && LABEL="$LABEL:fontfile=$FONT"
ffmpeg -y -loglevel error -i "$REPLAY" -itsoffset "$DELAY" -i "$CAM" -filter_complex \
  "[1:v]scale=${W}:-2,${LABEL},pad=iw+4:ih+4:2:2:color=0x10161b[cam];[0:v][cam]overlay=${X}:${Y}:eof_action=pass:enable='gte(t,${DELAY})'[v]" \
  -map "[v]" -c:v libx264 -preset slow -crf 20 -pix_fmt yuv420p -movflags +faststart "$OUT"
echo "written $OUT"
