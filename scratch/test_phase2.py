import json
import socket
import uuid
import sys
import time

from audiobench.daemon.client import DaemonClient

def main():
    client = DaemonClient()
    client._ensure_daemon_running()
    if not client.ping():
        print("Daemon is not running!")
        sys.exit(1)
        
    print("Testing operate_on...")
    res = client.operate_on(target="What is being discussed?", verb="summarize")
    print(json.dumps(res, indent=2))
    
    print("\nTesting pipeline...")
    # pipeline stream test
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(2.0)
    sock.connect(str(client._socket_path))
    request_id = str(uuid.uuid4())
    req = {
        "cmd": "pipeline",
        "args": {
            "steps": [
                {"verb": "search", "params": {"query": "test"}},
                {"verb": "summarize"}
            ]
        },
        "request_id": request_id
    }
    sock.sendall((json.dumps(req) + "\n").encode("utf-8"))
    
    buf = bytearray()
    while True:
        chunk = sock.recv(4096)
        if not chunk:
            break
        buf.extend(chunk)
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            response = json.loads(line.decode("utf-8"))
            print(json.dumps(response, indent=2))
            if response.get("status") == "ok" or response.get("status") == "error":
                return
                
    sock.close()

if __name__ == "__main__":
    main()
