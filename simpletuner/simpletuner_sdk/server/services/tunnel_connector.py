"""Give the connector the lifetime of its orchestrator, including abrupt shutdown."""

import os
import subprocess
import sys
import threading


def main():
    closed = threading.Event()

    def watch_owner():
        os.read(sys.stdin.fileno(), 1)
        closed.set()

    threading.Thread(target=watch_owner, daemon=True).start()
    with subprocess.Popen(sys.argv[1:], stdin=subprocess.DEVNULL) as child:
        while not closed.wait(0.25):
            if child.poll() is not None:
                return child.returncode
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
        return child.wait()


if __name__ == "__main__":
    sys.exit(main())
