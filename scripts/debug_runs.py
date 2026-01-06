"""Debug script to check GWOSC runs and GPS ranges."""

import requests

run_names = ["O1", "O2", "O3a", "O3b", "O4a"]

print("Available runs and GPS ranges:")
print("-" * 60)
for name in run_names:
    response = requests.get(f"https://gwosc.org/api/v2/runs/{name}?format=json")
    if response.status_code == 200:
        r = response.json()
        gps_start = r.get("gpsStart") or r.get("GPSstart") or r.get("gps_start")
        gps_end = r.get("gpsEnd") or r.get("GPSend") or r.get("gps_end")
        print(f"{name}: GPS {gps_start} - {gps_end}")
        # Print keys if GPS is None
        if gps_start is None:
            print(f"  Keys: {list(r.keys())}")
