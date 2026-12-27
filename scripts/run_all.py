"""
Runs all six scripts of the paper, saves what they print, and compares it with the expected output.

Run from the project folder:   python scripts/run_all.py       (less than a minute)
"""

# Every line of code has its explanation directly ABOVE it.

# os gives the settings of the computer, which each script receives.
import os
# subprocess starts another program (here: Python with one of the scripts) and collects what it prints.
import subprocess
# sys knows which Python is running now, so the same one is used for every script.
import sys
# Path builds file paths that work on Windows, Mac and Linux.
from pathlib import Path

# The project folder is one level above the folder "scripts".
root = Path(__file__).resolve().parent.parent
# Your results go into the folder "my_output".
out = root / "my_output"
# Make that folder. exist_ok=True means: no error if it is already there.
out.mkdir(exist_ok=True)
# Copy the settings of the computer and add one: print in the UTF-8 alphabet, so that Windows shows no strange letters.
settings = {**os.environ, "PYTHONIOENCODING": "utf-8"}
# The names of the scripts, in the order of the paper.
names = ["check_1_theorems", "check_2_errors_and_links", "check_3_comparison", "check_4_small_examples", "figure_1", "figure_2"]
# The number of scripts that stopped with an error. None so far.
failed = 0

# Take the scripts one after another.
for name in names:
    # Say which script is running. flush=True shows the text at once.
    print(f"{name} ... ", end="", flush=True)
    # Start the script, wait for its end, and collect everything it prints (error messages too).
    run = subprocess.run([sys.executable, str(root / "scripts" / f"{name}.py")], cwd=root, env=settings,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8")
    # Save the printed text in my_output.
    (out / f"{name}.txt").write_text(run.stdout, encoding="utf-8")
    # A script that ends normally gives the number 0. Any other number means that a check failed.
    if run.returncode != 0:
        # Count the failure.
        failed += 1
        # Say so, and show the last 500 letters of the output, where the error message is.
        print("FAILED\n" + run.stdout[-500:])
        # Go on with the next script.
        continue
    # Read the expected output, as a list of lines.
    expected = (root / "expected_output" / f"{name}.txt").read_text(encoding="utf-8").splitlines()
    # Your output, as a list of lines.
    mine = run.stdout.splitlines()
    # Count the lines that are not the same. The last part counts lines that only one of the two has.
    different = sum(a != b for a, b in zip(expected, mine)) + abs(len(expected) - len(mine))
    # Say that the script is fine, and whether the text is exactly the same.
    print("OK, same output" if different == 0 else f"OK, but {different} printed line(s) differ from the expected output")

# The final verdict.
print("ALL SCRIPTS PASSED" if failed == 0 else f"{failed} SCRIPT(S) FAILED")
# Tell the computer the result: 0 means everything is fine.
sys.exit(failed)
