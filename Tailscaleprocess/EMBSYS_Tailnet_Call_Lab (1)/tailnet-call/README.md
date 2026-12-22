# EMBSYS Tailnet Call Lab

Standalone two-browser WebRTC demo. Requires Chrome or Edge, a microphone and a camera on each participating device, and working Tailscale connectivity. Use test material only. No recording is included.

## On one Ubuntu host
Extract the zip, enter the tailnet-call directory, then:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python server.py
```
Keep the terminal open and note its room code. In a separate terminal:
```bash
tailscale status
tailscale serve status
sudo tailscale serve --bg --https=8443 http://127.0.0.1:8765
```
Enable MagicDNS/HTTPS certificates if prompted. Choose another unused HTTPS port if 8443 is already in use. Open the printed HTTPS URL (including :8443) on both test devices. Use the room code and Join call on both, allowing permissions. No need to install Python on the second device. End call on either side, then rejoin both for another call.

Stop the demo with Ctrl+C in the Python terminal and disable only its Serve listener:
```bash
sudo tailscale serve --https=8443 off
```
Do not reset the whole Serve configuration; LOS may be using port 443.

## Troubleshooting
- Check tailscale ping OTHER_DEVICE_NAME and tailscale status. For headless server hosting, also test connectivity between the two browsers' machines.
- Ensure you can load the HTTPS URL. A raw HTTP tailnet IP is not a secure context for camera/mic.
- Stop other camera-using apps during the isolated trial. Use headphones.
- This demo uses host ICE candidates, no public STUN or TURN. Tailnet reachability alone is not a guarantee that browsers can establish a media path. If WebRTC fails, inspect chrome://webrtc-internals, check endpoint firewall and ICE candidates, and consider a private TURN or SFU.
- Signaling is server-relayed; the media is peer-to-peer if ICE succeeds. Room code is only for the test, not production authorization.
- The camera toggle disables the outgoing video track; End call releases the capture devices.

The trial does not integrate the production camera, microphone, loan management or LOS auth. Do not use with real customer data. Browser camera and audio behavior must be validated on the actual two endpoints.
