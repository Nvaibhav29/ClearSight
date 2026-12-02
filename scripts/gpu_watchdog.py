"""
GPU Watchdog — kills training if temp gets too high.
Logs GPU stats every 60s. Safe threshold: 88°C for laptop GPU.
"""
import subprocess, time, sys, os

DANGER_TEMP = 88   # °C — kill training above this
WARN_TEMP   = 85   # °C — print warning
CHECK_EVERY = 30   # seconds

def get_gpu_stats():
    result = subprocess.run([
        "nvidia-smi",
        "--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw",
        "--format=csv,noheader,nounits"
    ], capture_output=True, text=True)
    if result.returncode != 0:
        return None
    parts = result.stdout.strip().split(", ")
    return {
        "temp":     int(parts[0]),
        "gpu_util": int(parts[1]),
        "mem_used": int(parts[2]),
        "mem_total":int(parts[3]),
        "power":    parts[4].strip()
    }

def find_training_pid():
    result = subprocess.run(["tasklist", "/FI", "IMAGENAME eq python.exe", "/FO", "CSV", "/NH"],
                            capture_output=True, text=True)
    pids = []
    for line in result.stdout.strip().split("\n"):
        if "python" in line.lower():
            parts = line.strip('"').split('","')
            if len(parts) >= 2:
                try:
                    pids.append(int(parts[1]))
                except:
                    pass
    return pids

print("🛡️  GPU Watchdog started")
print(f"   Danger threshold : {DANGER_TEMP}°C")
print(f"   Check interval   : {CHECK_EVERY}s")
print("-" * 50)

checks = 0
while True:
    stats = get_gpu_stats()
    checks += 1
    
    if not stats:
        print("⚠️  Could not read GPU stats")
        time.sleep(CHECK_EVERY)
        continue
    
    temp     = stats["temp"]
    util     = stats["gpu_util"]
    mem_used = stats["mem_used"]
    mem_tot  = stats["mem_total"]
    power    = stats["power"]
    
    status = "✅ OK"
    if temp >= DANGER_TEMP:
        status = "🔴 DANGER"
    elif temp >= WARN_TEMP:
        status = "🟡 WARM"

    print(f"[Check #{checks}] {status}  Temp={temp}°C  GPU={util}%  VRAM={mem_used}/{mem_tot}MB  Power={power}W")

    if temp >= DANGER_TEMP:
        print(f"\n🚨 TEMP {temp}°C >= {DANGER_TEMP}°C — PAUSING TRAINING TO PROTECT GPU!")
        # Kill training python processes
        pids = find_training_pid()
        for pid in pids:
            try:
                subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)
                print(f"   Killed PID {pid}")
            except:
                pass
        print("   Training stopped. GPU will cool down.")
        print("   Restart training once temp drops below 75°C")
        sys.exit(1)

    time.sleep(CHECK_EVERY)
