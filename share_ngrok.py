"""
PoseTrust — Share local Streamlit app via ngrok public URL.
Usage:
    1. Make sure Streamlit is running on port 8501:
       cd frontend && streamlit run app.py
    2. Set your ngrok authtoken (first time only):
       Get a free token from https://dashboard.ngrok.com/get-started/your-authtoken
    3. Run this script:
       python share_ngrok.py
"""

import os
import sys
import time
from pyngrok import ngrok, conf


def main():
    port = 8501

    # Check if authtoken is configured or passed via env var
    token = os.environ.get("NGROK_AUTHTOKEN")
    if not token:
        # Check if already saved in ngrok config
        config_path = conf.get_default().config_path
        has_saved_token = False
        if config_path and os.path.exists(config_path):
            with open(config_path, "r") as f:
                if "authtoken" in f.read():
                    has_saved_token = True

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
        ngrok.set_auth_token(token)

    print(f"\nStarting ngrok tunnel to http://localhost:{port} ...")
    tunnel = ngrok.connect(port, "http")
    print("\n" + "=" * 60)
    print(f"PUBLIC URL (share with your team):")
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
