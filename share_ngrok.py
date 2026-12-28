"""
PoseTrust — Share local FastAPI + Frontend via ngrok public URL.
Usage:
    1. Start backend (which also serves frontend on port 8000):
       cd backend && uvicorn main:app --host 0.0.0.0 --port 8000
    2. Run this script:
       python share_ngrok.py
"""

import os
import sys
import time
from pyngrok import ngrok, conf


def main():
    port = 8000

    token = os.environ.get("NGROK_AUTHTOKEN")
    if not token:
        candidates = [
            conf.get_default().config_path,
            os.path.join(os.environ.get("LOCALAPPDATA", ""), "ngrok", "ngrok.yml"),
            os.path.expanduser("~/.config/ngrok/ngrok.yml"),
            os.path.expanduser("~/.ngrok2/ngrok.yml"),
        ]
        has_saved_token = False
        for cfg_path in candidates:
            if cfg_path and os.path.exists(cfg_path):
                with open(cfg_path, "r", encoding="utf-8", errors="ignore") as f:
                    if "authtoken" in f.read():
                        has_saved_token = True
                        break

        if not has_saved_token:
            print("=" * 60)
            print("First-time ngrok setup:")
            print("1. Sign up / log in (free) at: https://dashboard.ngrok.com")
            print("2. Copy your Authtoken from:")
            print("   https://dashboard.ngrok.com/get-started/your-authtoken")
            print("=" * 60)
            token = input("Paste your ngrok authtoken here: ").strip()
            if not token:
                print("No token provided. Exiting.")
                sys.exit(1)
            ngrok.set_auth_token(token)
    else:
        try:
            ngrok.set_auth_token(token)
        except Exception as e:
            if "already set" not in str(e).lower():
                raise

    print(f"\nStarting ngrok tunnel to http://localhost:{port} ...")
    tunnel = ngrok.connect(port, "http")
    print("\n" + "=" * 60)
    print("PUBLIC URL (share with your team):")
    print(f"  {tunnel.public_url}")
    print("=" * 60)
    print("\nKeep this terminal open while your team is testing.")
    print("Press Ctrl+C to stop sharing.\n")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nClosing ngrok tunnel...")
        ngrok.disconnect(tunnel.public_url)
        ngrok.kill()
        print("Stopped.")


if __name__ == "__main__":
    main()
