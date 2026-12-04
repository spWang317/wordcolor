#!/bin/zsh
# Make the capture start by itself when this user logs in (after a restart or power cut). Undo: ./autostart.sh off
cd "$(dirname "$0")"; DIR=$(pwd); PL=~/Library/LaunchAgents/kr.wordcolor.capture.plist
if [ "${1:-on}" = "off" ]; then launchctl unload "$PL" 2>/dev/null; rm -f "$PL"; echo "autostart off"; exit 0; fi
mkdir -p ~/Library/LaunchAgents
cat > "$PL" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>kr.wordcolor.capture</string>
  <key>ProgramArguments</key><array><string>/bin/zsh</string><string>$DIR/run.sh</string></array>
  <key>WorkingDirectory</key><string>$DIR</string>
  <key>RunAtLoad</key><true/>
  <key>StandardOutPath</key><string>$DIR/autostart_out.txt</string>
  <key>StandardErrorPath</key><string>$DIR/autostart_out.txt</string>
</dict></plist>
PLIST
launchctl load "$PL" && echo "autostart on: capture starts at login (stop: touch STOP; remove: ./autostart.sh off)"
