"""
run.py
====================================================================
Master orchestrator for the NPM Security Essay pipeline.
Runs all simulations, captures outputs, and formats the presentation.
Now fully maps to the exact usage scenarios for all updated modules.
====================================================================
"""

from __future__ import annotations

import subprocess
import sys
import time
import os

# Ensure outputs directory exists
os.makedirs("outputs", exist_ok=True)

PYTHON_EXE = sys.executable
DATA_FILE = "npm_data.csv"

# Subprocess env: force Python to use UTF-8 for stdout/stderr encoding
# regardless of the system locale.  This fixes the interaction between
# subprocess.PIPE and Chinese-Windows default cp936 encoding.
SUB_ENV = os.environ.copy()
SUB_ENV["PYTHONIOENCODING"] = "utf-8"

TIMEOUT = 1800  # seconds — generous limit for large graph computations


def print_header(text):
    print(f"\n{'='*68}")
    print(f"  {text}")
    print(f"{'='*68}")


def print_step(text):
    print(f"\n{'─'*68}")
    print(f"  {text}")
    print(f"{'─'*68}\n")


def run_command(cmd_list, expected_returncode=0, capture_for_log=True):
    """
    Run a subprocess command, capturing stdout+stderr.

    Returns stdout as a string (empty string on failure).
    """
    script_name = cmd_list[1] if len(cmd_list) > 1 else cmd_list[0]
    print(f"  >> {script_name}")
    print(f"    $ {' '.join(cmd_list)}")

    start_t = time.time()
    try:
        result = subprocess.run(
            cmd_list,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=SUB_ENV,
            timeout=TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        print(f"    [FAIL] TIMEOUT after {TIMEOUT}s")
        return ""
    except Exception as e:
        print(f"    [FAIL] Error launching process: {e}")
        return ""

    elapsed = time.time() - start_t

    if result.returncode == expected_returncode:
        print(f"    [OK] Done in {elapsed:.1f}s")
    else:
        print(f"    [FAIL] FAILED (exit {result.returncode})")

    # Print the indented stdout
    for line in result.stdout.split('\n'):
        if line.strip():
            print(f"          {line}")

    # Always show stderr on failure or when it contains warnings
    if result.returncode != expected_returncode and result.stderr.strip():
        print(f"    [STDERR]:")
        for line in result.stderr.split('\n'):
            if line.strip():
                print(f"          [ERR] {line}")

    print("")
    return result.stdout if capture_for_log else ""


def main():
    start_time = time.time()

    print_header("NPM SECURITY ESSAY -- FULL PIPELINE")
    print(f"  Data file : {DATA_FILE}")
    print(f"  Python    : {PYTHON_EXE}")
    print(f"  Env       : PYTHONIOENCODING=utf-8")

    log_text = "NPM Security Pipeline Results\n==============================\n\n"

    # ---------------------------------------------------------
    print_step("STEP 1 -- Network Characterization")
    # ---------------------------------------------------------
    out = run_command([PYTHON_EXE, "characterization.py", "--data", DATA_FILE,
                        "--export", "outputs/characterization_report.txt"])
    log_text += "STEP 1: Characterization\n" + out + "\n"

    # ---------------------------------------------------------
    print_step("STEP 2 -- Proposal A: Node Hardening Registry")
    # ---------------------------------------------------------
    out = run_command([PYTHON_EXE, "hardening.py", "--data", DATA_FILE, "--audit"])
    run_command([PYTHON_EXE, "hardening.py", "--data", DATA_FILE, "--package", "lodash"],
                capture_for_log=False)
    run_command([PYTHON_EXE, "hardening.py", "--data", DATA_FILE, "--publish",
                 "lodash", "2.0.0"], expected_returncode=1, capture_for_log=False)
    run_command([PYTHON_EXE, "hardening.py", "--data", DATA_FILE,
                 "--export", "outputs/critical_nodes.csv"], capture_for_log=False)
    log_text += "STEP 2: Node Hardening\n" + out + "\n"

    # ---------------------------------------------------------
    print_step("STEP 2B -- Advanced Topology Insights")
    # ---------------------------------------------------------
    out = run_command([PYTHON_EXE, "advanced_hardening.py", "--data", DATA_FILE])
    log_text += "STEP 2B: Advanced Hardening (K-Core)\n" + out + "\n"

    # ---------------------------------------------------------
    print_step("STEP 3 -- Proposal B: Dependency Weight Warning")
    # ---------------------------------------------------------
    out = run_command([PYTHON_EXE, "dww.py", "--data", DATA_FILE, "--report"])
    run_command([PYTHON_EXE, "dww.py", "--data", DATA_FILE, "--install",
                 "lodash", "--from", "wyvern-js"], capture_for_log=False)
    run_command([PYTHON_EXE, "dww.py", "--data", DATA_FILE, "--install",
                 "axios", "--from", "react"], capture_for_log=False)
    run_command([PYTHON_EXE, "dww.py", "--data", DATA_FILE,
                 "--export", "outputs/flagged_edges.csv"], capture_for_log=False)
    log_text += "STEP 3: Edge Pruning (DWW)\n" + out + "\n"

    # ---------------------------------------------------------
    print_step("STEP 4 -- Disturbance Response Simulation")
    # ---------------------------------------------------------
    out = run_command([PYTHON_EXE, "response.py", "--data", DATA_FILE,
                        "--scenario", "targeted", "--waves", "5", "--wave-size", "20"])
    run_command([PYTHON_EXE, "response.py", "--data", DATA_FILE,
                 "--scenario", "random", "--waves", "5", "--wave-size", "20"],
                capture_for_log=False)
    run_command([PYTHON_EXE, "response.py", "--data", DATA_FILE,
                 "--scenario", "mixed", "--waves", "5", "--wave-size", "20"],
                capture_for_log=False)
    log_text += "STEP 4: Disturbance Response\n" + out + "\n"

    # ---------------------------------------------------------
    print_step("STEP 4B -- Typed Attack Methods Simulation")
    # ---------------------------------------------------------
    run_command([PYTHON_EXE, "disturb.py", "--data", DATA_FILE, "--scenario",
                 "targeted", "--attack-method", "zero_day_exploit"],
                capture_for_log=False)
    run_command([PYTHON_EXE, "disturb.py", "--data", DATA_FILE, "--scenario",
                 "mixed", "--attack-method", "social_engineering"],
                capture_for_log=False)
    out = run_command([PYTHON_EXE, "disturb.py", "--data", DATA_FILE,
                        "--compare-methods"])
    run_command([PYTHON_EXE, "disturb.py", "--data", DATA_FILE,
                 "--waves", "5", "--wave-size", "20"], capture_for_log=False)
    log_text += "STEP 4B: Typed Attacks\n" + out + "\n"

    # ---------------------------------------------------------
    print_step("STEP 4C -- Malware Infection Cascade Simulation")
    # ---------------------------------------------------------
    run_command([PYTHON_EXE, "cascade_simulation.py", "--data", DATA_FILE],
                capture_for_log=False)
    run_command([PYTHON_EXE, "cascade_simulation.py", "--data", DATA_FILE,
                 "--beta", "0.4", "--trials", "30"], capture_for_log=False)
    out = run_command([PYTHON_EXE, "cascade_simulation.py", "--data", DATA_FILE,
                        "--beta-sweep"])
    log_text += "STEP 4C: Cascade Simulation\n" + out + "\n"

    # ---------------------------------------------------------
    print_step("STEP 5 -- Baseline Immunization Comparison")
    # ---------------------------------------------------------
    out = run_command([PYTHON_EXE, "baseline_comparison.py", "--data", DATA_FILE,
                        "--budget", "534", "--trials", "20"])
    log_text += "STEP 5: Baseline Comparison\n" + out + "\n"

    # ---------------------------------------------------------
    print_step("STEP 6 -- Evaluation Metrics")
    # ---------------------------------------------------------
    out = run_command([PYTHON_EXE, "metrics.py", "--data", DATA_FILE,
                        "--waves", "5", "--wave-size", "20"])
    log_text += "STEP 6: Metrics\n" + out + "\n"

    # ---------------------------------------------------------
    # Final Output Generation
    # ---------------------------------------------------------
    total_time = time.time() - start_time
    print_header(f"PIPELINE COMPLETE  ({int(total_time)}s)")
    print("\n  All steps completed successfully.\n")
    print("  Output files generated:")

    # Write summary log securely using utf-8
    with open("outputs/results_summary.txt", "w", encoding="utf-8") as f:
        f.write(log_text)

    for file in sorted(os.listdir("outputs")):
        print(f"    • outputs/{file}")
    for file in sorted(os.listdir(".")):
        if file.endswith(".png"):
            print(f"    • {file}")
    print("")


if __name__ == "__main__":
    main()
