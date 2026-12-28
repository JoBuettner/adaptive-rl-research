"""Read-only check that the research branch on origin points at this exact commit."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRANCH = "codex/mechanism-adaptation"


def git(*args):
    import os
    result = subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30,
        errors="replace", env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )
    if result.returncode:
        # Remote errors may contain credential-bearing addresses.
        raise RuntimeError(f"git {args[0]} failed (exit {result.returncode})")
    return result.stdout.strip()


def main():
    ref = f"refs/heads/{BRANCH}"
    try:
        local = git("rev-parse", "--verify", "HEAD^{commit}")
        print(f"Local HEAD: {local}")
        dirty = git("status", "--porcelain", "--untracked-files=normal")
        rows = git("ls-remote", "--refs", "origin", ref).splitlines()
        matches = [r.split()[0] for r in rows if r.split()[1:] == [ref]]
        if len(matches) != 1:
            print(f"Unverified: unable to find a unique origin/{BRANCH}.")
            return 1
        print(f"Remote origin/{BRANCH}: {matches[0]}")
        if local != matches[0]:
            print("Unverified: revisions differ. Inspect the histories before proceeding.")
            return 1
        print("Verified: the remote branch points to local HEAD.")
        if dirty:
            print("Warning: uncommitted or untracked work exists outside the checkpoint.")
            return 2
        print("Clean working tree. Ignored files and external artifacts are outside this check.")
        return 0
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"Unverified: {exc}. Check Git, repository access and connectivity.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
