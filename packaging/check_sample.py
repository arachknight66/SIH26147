"""Decode the shipped sample with an installed command, given as arguments. Used by the Packages workflow."""
import json
import subprocess
import sys

out = subprocess.run([*sys.argv[1:], "--sample"], capture_output=True, text=True, check=True).stdout
report, = json.loads(out).values()
texts = [bytes.fromhex(frame["payload_hex"]).decode().strip() for frame in report["frames"] if frame["status"] == "CONFIRMED"]
assert texts == [f"Sample frame {number:02d} of 24" for number in range(1, 25)], texts
print("24 sample frames confirmed by version", report["application_version"])
