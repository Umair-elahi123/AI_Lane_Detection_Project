#!/bin/bash
while true
do
  echo "🔁 Starting FFmpeg Stream with loop2.mp4..."
  ffmpeg -re -stream_loop -1 -i loop2.mp4 \
    -c copy -f rtsp rtsp://localhost:8554/mystream
  echo "⚠️ FFmpeg crashed. Restarting in 3 seconds..."
  sleep 3
done

