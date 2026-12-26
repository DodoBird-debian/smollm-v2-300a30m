"""Supervised resumable training runner for SmolLM v2 with lockfile & graceful pause forwarding."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("runs/smollm2_300m"))
    p.add_argument("--config", type=Path, default=Path("configs/smollm2_300m.json"))
    p.add_argument("--data", type=Path, default=Path("data/fineweb_edu_16k"))
    p.add_argument("--tokens", type=int, default=1_000_000_000)
    p.add_argument("--lr-horizon-tokens", type=int, default=1_000_000_000)
    p.add_argument("--milestone-every", type=int, default=25_000_000)
    p.add_argument("--save-every-steps", type=int, default=15)
    p.add_argument("--microbatch", type=int, default=4)
    p.add_argument("--sequences-per-update", type=int, default=32)
    p.add_argument("--sequence", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    args.run.mkdir(parents=True, exist_ok=True)
    pause_file = args.run / "PAUSE"
    if pause_file.exists():
        print(f"Clearing stale pause file {pause_file} before launch.", flush=True)
        pause_file.unlink()

    lock_path = args.run / "trainer.lock"
    with lock_path.open("w") as lf:
        try:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another trainer is already holding {lock_path}")

        cmd = [
            sys.executable,
            "-m",
            "smollm2.train",
            "--config",
            str(args.config),
            "--data",
            str(args.data),
            "--run",
            str(args.run),
            "--tokens",
            str(args.tokens),
            "--lr-horizon-tokens",
            str(args.lr_horizon_tokens),
            "--milestone-every",
            str(args.milestone_every),
            "--save-every-steps",
            str(args.save_every_steps),
            "--microbatch",
            str(args.microbatch),
            "--sequences-per-update",
            str(args.sequences_per_update),
            "--sequence",
            str(args.sequence),
            "--lr",
            str(args.lr),
            "--device",
            str(args.device),
        ]
        if args.compile:
            cmd.append("--compile")
        if args.resume or (args.run / "latest.pt").exists():
            cmd.append("--resume")

        print("Launching:", " ".join(cmd), flush=True)
        proc = subprocess.Popen(cmd)
        lf.seek(0)
        lf.truncate()
        lf.write(f"runner={os.getpid()}\ntrain={proc.pid}\n")
        lf.flush()

        forwarded = False

        def forward_stop(signum, _frame):
            nonlocal forwarded
            if not forwarded and proc.poll() is None:
                forwarded = True
                print(
                    f"[run_train] Caught signal {signum}; sending SIGTERM to trainer PID {proc.pid} and waiting for clean save...",
                    flush=True,
                )
                proc.send_signal(signal.SIGTERM)

        signal.signal(signal.SIGTERM, forward_stop)
        signal.signal(signal.SIGINT, forward_stop)
        if hasattr(signal, "SIGUSR1"):
            signal.signal(signal.SIGUSR1, forward_stop)

        while True:
            try:
                rc = proc.wait()
                break
            except KeyboardInterrupt:
                forward_stop(signal.SIGINT, None)
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
