"""Run with 64-bit Python 3.11. The project training environment stays untouched."""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "private" / "im04"


def main():
    if sys.version_info[:2] != (3, 11) or sys.maxsize <= 2**32:
        raise SystemExit("Use 64-bit Python 3.11 (Windows: py -3.11).")
    if "--help" in sys.argv or "-h" in sys.argv:
        print("reproduce.py [--cache DIR] [--offline] [--verify-only]")
        return
    env = ROOT / ".venv"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    req = HERE / "requirements.txt"
    if not python.exists():
        subprocess.run([sys.executable, "-I", "-m", "venv", str(env)], check=True)
    versions = dict(line.split("==") for line in req.read_text().splitlines() if line)
    probe = ("import importlib.metadata as m, sys; "
             f"sys.exit(not all(m.version(k)==v for k,v in {versions!r}.items()))")
    if subprocess.run([python, "-I", "-c", probe], stderr=subprocess.DEVNULL).returncode:
        if "--offline" in sys.argv:
            raise SystemExit("Install requirements.txt in private/im04/.venv before offline use.")
        subprocess.run([python, "-I", "-m", "pip", "install", "--only-binary=:all:",
                        "-r", req], check=True)
    clean = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME"):
        clean.pop(key, None)
    raise SystemExit(subprocess.call([python, "-s", "-u", HERE / "pack04.py", *sys.argv[1:]], env=clean))


if __name__ == "__main__":
    main()
