"""Run one submission bundle on a fresh Lium pod and collect its outputs (D-60..D-62).

Pod-side flow (outer container, root, has internet):
  build the harness image -> extract the bundle -> run the miner code in an INNER
  container: --network none, no capabilities, no-new-privileges, read-only rootfs,
  unprivileged user, pids/memory limits, GPU passed through -> copy outputs back.
The pod is deleted in `finally`, whatever happens.
"""

from __future__ import annotations

import contextlib
import json
import logging
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from humanizer_eval.runner.bundle import MAX_BUNDLE_BYTES, inspect_bundle
from humanizer_eval.runner.lium import LiumClient

log = logging.getLogger(__name__)

HARNESS_DIR = Path(__file__).resolve().parents[3] / "harness"
IMAGE = "humeval-harness:v1"
#: the harness's base image (harness/Dockerfile FROM). A pod never pulls it from a registry: on 2026-11-26
#: Lium nodes got Docker Hub (and mirror.gcr.io) at ~90 KB/s, so a build never finished. We host the
#: `docker save` of it on our HF repo (pinned commit, checked by sha256); pods fetch HF at ~70 MB/s.
BASE_IMAGE = "pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime"
BASE_IMAGE_URL = (
    "https://huggingface.co/sergak0/sn32-kings/resolve/3da9552a07fad8ded4f8f851f1a1abb1eb27dea6/"
    "harness/pytorch-2.7.1-cuda12.8-cudnn9-runtime.tar"
)
BASE_IMAGE_SHA256 = "2832d13baa70c167e7cb54c4994d71e0f0ca08e6e6d24bf01b2662b1018ac872"
TEMPLATE_DIND = "cbc0ffdc-aa35-441a-abaa-170a87c51a64"  # Lium "Pytorch (Cuda + DinD)"
RESULT_CAP_BYTES = 64 * 1024**2  # outputs.jsonl fetched from the pod: 500 x 20k chars fits easily
JOB_CONTAINER = "humeval-job"
#: the harness stops the miner's code at the time limit (SIGALRM, inside its own process, so the miner can
#: switch it off); the pod KILLS the container this long after the limit, from outside, whatever it does
KILL_GRACE_S = 120
#: a run longer than its limit by more than this (container start included) is scored with the outputs it
#: had written at limit + this, not with what it wrote after switching the alarm off
OVER_LIMIT_SLACK_S = 30


def inner_docker_cmd(seed: int, time_limit_s: int, *, gpus: bool = True, memory: str = "48g") -> list[str]:
    """The hardened `docker run` for miner code. Kept as data so tests can assert every flag."""
    cmd = [
        "docker",
        "run",
        "--name",  # no --rm: the pod script inspects whether it started, then removes it
        JOB_CONTAINER,
        "--log-driver",
        "none",  # stdout is capped by the pod script; docker's own log files would fill the disk
        "--network",
        "none",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,exec,size=16g",
        "--pids-limit",
        "4096",
        "--memory",
        memory,
        "--user",
        "65534:65534",
        "-e",
        "HOME=/tmp",
        "-e",
        f"HUMEVAL_SEED={int(seed)}",
        "-e",
        f"HUMEVAL_TIME_LIMIT={int(time_limit_s)}",
        "-v",
        "/work/sub:/sub:ro",
        "-v",
        "/work/in:/in:ro",
        "-v",
        "/work/out:/out:rw",
    ]
    if gpus:
        cmd += ["--gpus", "all"]
    return [*cmd, IMAGE]


#: marks the stage the job is in (read at the deadline) and appends it with its time to /work/STAGES, which
#: comes back to the orchestrator with every run (how long the download, the build and the run took)
STAGE_FN = """stage() {
  { echo "$1" > /work/STAGE; } 2>/dev/null || true
  { echo "$1 $(date +%s)" >> /work/STAGES; } 2>/dev/null || true
}
"""


def get_fn(max_bytes: int) -> str:
    """Shell function ``get URL``: the body to stdout, the HTTP status to /work/http_code, curl's exit codes.
    Parallel ranged download (runner/pfetch.py); curl over one connection where that script cannot run."""
    return f"""get() {{
  r=90
  if [ -f /work/pfetch.py ] && command -v python3 >/dev/null; then
    python3 /work/pfetch.py "$1" --max-bytes {int(max_bytes)} --code-file /work/http_code \\
      --connections {PFETCH_CONNECTIONS} 2>>/work/fetch.log; r=$?
  fi
  if [ $r -eq 90 ]; then
    # -f: an HTTP error writes nothing into the stream (only then can --retry start over cleanly)
    # a transfer stalled under 1 KB/s for 5 min ends (exit 28: ours) instead of waiting for the setup deadline
    curl -fsSL --proto =https --proto-redir =https --retry 3 --connect-timeout 30 --speed-limit 1024 \\
      --speed-time 300 --max-filesize {int(max_bytes)} \\
      -o /dev/fd/3 -w '%{{http_code}}' "$1" 3>&1 >/work/http_code 2>>/work/fetch.log; r=$?
  fi
  return $r
}}
"""


def pod_script(seed: int, time_limit_s: int, gpus: bool = True, grace_s: int = KILL_GRACE_S) -> str:
    inner = " ".join(shlex.quote(c) for c in inner_docker_cmd(seed, time_limit_s, gpus=gpus))
    kill_at = int(time_limit_s) + int(grace_s)
    gpu = "--gpus all " if gpus else ""
    return (
        STAGE_FN
        + get_fn(BASE_IMAGE_MAX_BYTES)
        + f"""set -e
# the stage the job is in (read at the deadline; /work/STAGES keeps every stage with its start time)
stage ours_setup
# room kept for our own report files whatever the miner's code writes (it can fill /work/out)
fallocate -l 160M /work/.reserve 2>/dev/null || dd if=/dev/zero of=/work/.reserve bs=1M count=160 2>/dev/null
infra() {{ rm -f /work/.reserve; printf '{{"error": "%s"}}\\n' "$1" > /work/infra_error.json; exit 0; }}
(docker info >/dev/null 2>&1) || (nohup dockerd >/tmp/dockerd.log 2>&1 & sleep 8)
if ! docker image inspect {BASE_IMAGE} >/dev/null 2>&1; then
  stage ours_base_image
  get "{BASE_IMAGE_URL}" > /work/base.tar || infra base_download
  echo "{BASE_IMAGE_SHA256}  /work/base.tar" | sha256sum -c --status || infra base_sha256
  docker load -i /work/base.tar >/work/load.log 2>&1 || infra base_load
  rm -f /work/base.tar
fi
# the legacy builder uses the loaded base as it is (never contacts a registry)
stage ours_build
DOCKER_BUILDKIT=0 docker build -q -t {IMAGE} /work/harness >/work/build.log 2>&1 || infra build
# our pod must start a container and see its GPU before any miner code runs
docker run --rm --network none {gpu}--entrypoint {"nvidia-smi" if gpus else "true"} {IMAGE} {"-L" if gpus else ""} \\
  >/work/probe.log 2>&1 || infra gpu
# /work/sub: unpacked and checked by the download stage, every file readable by the run's user
rm -rf /work/out && mkdir -p /work/out /work/result
chmod -R a+rX /work/in
chown 65534:65534 /work/out
# inodes for the report files now: the miner's code could use them all up
: > /work/pod.json; : > /work/result/outputs.jsonl; : > /work/result/meta.json; : > /work/result/run.log
: > /work/snap_outputs.jsonl
set +e
stage miner_run
t0=$(date +%s)
# what the miner's code had written at its time limit: a run that switched the alarm off gains nothing
# (never blocks: no symlink, non-blocking open, so a FIFO swapped in by the miner yields nothing)
( sleep {int(time_limit_s) + OVER_LIMIT_SLACK_S}
  timeout 60 dd if=/work/out/outputs.jsonl of=/work/snap_outputs.jsonl iflag=nofollow,nonblock bs=1M \\
    count={RESULT_CAP_BYTES // 2**20} 2>/dev/null ) &
snap=$!
# SIGTERM to the docker CLI does not stop the container (its PID 1 ignores it): kill it by name;
# its stdout is capped (and drained, so the container never blocks on a full pipe)
timeout -k 15 {kill_at} {inner} 2>&1 | {{ head -c 52428800 > /work/inner.log; cat > /dev/null; }}
code=${{PIPESTATUS[0]}}
secs=$(( $(date +%s) - t0 ))
killed=false
if [ $secs -ge {kill_at} ]; then killed=true; docker kill {JOB_CONTAINER} >/dev/null 2>&1; fi
# a container that never started (docker could not create it: mounts, runtime) is our failure, whatever
# the exit code says; a started one records its start time, which the miner's code cannot change
started=true
case "$(docker inspect -f '{{{{.State.StartedAt}}}}' {JOB_CONTAINER} 2>/dev/null)" in ""|0001-*) started=false ;; esac
docker rm -f {JOB_CONTAINER} >/dev/null 2>&1 || true
rm -f /work/.reserve
stage ours_collect
over=false
if [ $secs -gt {int(time_limit_s) + OVER_LIMIT_SLACK_S} ]; then over=true; else kill $snap 2>/dev/null; fi
docker_failed=false
case "$code" in 125|126|127) docker_failed=true ;; esac
info="{{\\"exit\\": $code, \\"seconds\\": $secs, \\"killed_at_limit\\": $killed, \\"over_limit\\": $over, \\"docker_failed\\": $docker_failed, \\"started\\": $started, \\"kernel\\": \\"$(uname -r)\\"}}"
echo "$info" > /work/pod.json
# /work/out is writable by the miner's code: copy only regular files, size-capped, for the orchestrator
for f in outputs.jsonl:{RESULT_CAP_BYTES} meta.json:1048576; do
  n=${{f%%:*}}; cap=${{f##*:}}
  if [ -f /work/out/$n ] && [ ! -L /work/out/$n ]; then head -c $cap /work/out/$n > /work/result/$n; fi
done
if [ "$over" = true ]; then
  for i in $(seq 1 90); do kill -0 $snap 2>/dev/null || break; sleep 1; done; kill $snap 2>/dev/null
  cp /work/snap_outputs.jsonl /work/result/outputs.jsonl; fi
tail -c 1048576 /work/inner.log > /work/result/run.log 2>/dev/null || true
"""
    )


@dataclass
class PodSession:
    host: str
    port: str
    key: Path
    opts: list[str] = field(
        default_factory=lambda: [
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "ConnectTimeout=20",
            "-o",
            "LogLevel=ERROR",
        ]
    )

    def run(self, script: str, timeout: int) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["ssh", "-i", str(self.key), "-p", self.port, *self.opts, self.host, "bash -s"],
            input=script,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def put(self, local: Path, remote: str, timeout: int = 1800) -> None:
        subprocess.run(
            [
                "scp",
                "-r",
                "-i",
                str(self.key),
                "-P",
                self.port,
                *self.opts,
                str(local),
                f"{self.host}:{remote}",
            ],
            check=True,
            capture_output=True,
            timeout=timeout,
        )

    def get(self, remote: str, local: Path, timeout: int = 600) -> None:
        subprocess.run(
            [
                "scp",
                "-r",
                "-i",
                str(self.key),
                "-P",
                self.port,
                *self.opts,
                f"{self.host}:{remote}",
                str(local),
            ],
            check=True,
            capture_output=True,
            timeout=timeout,
        )


def _ssh_target(pod: dict[str, Any]) -> tuple[str, str]:
    parts = shlex.split(pod.get("ssh_connect_cmd") or "")
    host = next((p for p in parts if "@" in p), None)
    port = parts[parts.index("-p") + 1] if "-p" in parts else "22"
    if not host:
        raise RuntimeError("cannot parse ssh_connect_cmd")
    return host, port


BUNDLE_PY = Path(__file__).resolve().parent / "bundle.py"  # stdlib only: runs on the pod as a script
PFETCH_PY = Path(__file__).resolve().parent / "pfetch.py"  # stdlib only: runs on the pod as a script
#: one curl connection to HF gave ~10 MB/s on Lium pods (2026-12-28); ranges over several go in parallel
PFETCH_CONNECTIONS = 8
#: the docker save of the base image is ~3-4 GB; this only bounds a wrong file
BASE_IMAGE_MAX_BYTES = 20 * 1024**3
POLL_SECONDS = 30
#: /work on the pod's largest filesystem: on Lium the root overlay holds ~26 GB, the pod's volume at /root
#: ~100-260 GB; a 30 GB bundle filled the root and stalled a miner's run (2026-12-01). The volume is a FUSE
#: (gocryptfs) mount that docker cannot bind into a container (runc: "change mount propagation through
#: procfd ... no such file or directory", a miner charged for our failure, 2026-12-01), so /work is an
#: ext4 image on it, loop-mounted: a real block filesystem. Where that fails /work stays on the root.
WORKDIR_IMG = "/root/humeval-work.img"
#: inodes of /work at least: 5x the bundle's member cap (runner/bundle.py MAX_MEMBERS), room for what the
#: run writes besides (256 MB of inode tables, on an image of 20 GB or more)
WORKDIR_MIN_INODES = 1_048_576
WORKDIR_SETUP = (
    "mkdir -p /work; v=$(df --output=avail -B1 /root 2>/dev/null | tail -1); "
    "w=$(df --output=avail -B1 /work | tail -1); "
    'if [ "${v:-0}" -gt "$w" ] && ! mountpoint -q /work; then '
    "s=$(( v - 4294967296 )); if [ $s -gt 429496729600 ]; then s=429496729600; fi; "
    # one inode per 256 KiB, never fewer than WORKDIR_MIN_INODES: a bundle's members always fit
    f"n=$(( s / 262144 )); if [ $n -lt {WORKDIR_MIN_INODES} ]; then n={WORKDIR_MIN_INODES}; fi; "
    f"rm -f {WORKDIR_IMG}; "
    f"{{ truncate -s $s {WORKDIR_IMG} && mkfs.ext4 -q -F -m 0 -N $n "
    f"-E lazy_itable_init=1,lazy_journal_init=1 {WORKDIR_IMG} && mount -o loop {WORKDIR_IMG} /work; }} "
    f">/dev/null 2>&1 || {{ umount /work 2>/dev/null; rm -f {WORKDIR_IMG}; }}; fi; "
    "df -B1 --output=avail /work | tail -1"
)
#: our setup before the miner's code starts: download (up to 50 GB) checked and unpacked in one pass, the base
#: image, the build, the GPU probe. The miner's own window (its time limit, the kill grace, the slack and
#: COLLECT_SECONDS) starts only when its run starts, so a slow pod never shortens it (owner, 2026-12-29:
#: the limit is the same for everyone). 2 h + the window + the rent wait stay inside the 4 h pod lifetime.
SETUP_SECONDS = 7200
#: after the miner's container ends: kill, inspect, remove, copy the capped results
COLLECT_SECONDS = 300


#: what the pod-side checker's exit codes mean (runner/bundle.py, ``EXIT_*``): its verdict follows the HTTP
#: status (a 4xx is the miner's, anything else that failed is the network's) and, for the verdicts made
#: only at the end (sha256, incomplete), whether the download completed
_UNPACK_VERDICT = """case "$prc" in
  0) ;;
  1) fail invalid ;;
  5) fail too_big ;;
  3) infra disk "$code/curl$rc" ;;
  2) [ "$rc" -eq 0 ] || infra download "$code/curl$rc"; fail sha256 ;;
  *) [ "$rc" -eq 0 ] || infra download "$code/curl$rc"; fail invalid ;;
esac"""


def _unpack_head() -> str:
    return (
        STAGE_FN
        + """set -u
stage ours_download
# the bundle is unpacked as it streams in (checked member by member, its sha256 compared at the end), so a
# failure removes what was unpacked first: a part that filled the disk would keep the error report out
fail() { rm -rf /work/sub; printf '{"error": "%s"}\\n' "$1" > /work/bundle_error.json; exit 0; }
# a 4xx (the file is gone, no access) is the miner's; no answer, DNS or a 5xx is the network's or the host's
infra() { rm -rf /work/sub; printf '{"error": "%s", "http": "%s"}\\n' "$1" "$2" > /work/infra_error.json; exit 0; }
rm -rf /work/sub && mkdir -p /work/sub
"""
    )


def _archive_flag(archive_bytes: int | None) -> str:
    """The checker's ``--archive-bytes`` (a full disk past twice the archive is the bundle's), when known."""
    return f" --archive-bytes {int(archive_bytes)}" if archive_bytes and int(archive_bytes) > 0 else ""


def fetch_script(url: str, sha256: str, max_bytes: int = MAX_BUNDLE_BYTES, archive_bytes: int | None = None) -> str:
    """Pod side: download a remote bundle and unpack it in ONE pass: the download (runner/pfetch.py, parallel
    ranges written in order; curl where it cannot run) streams into the checker
    (runner/bundle.py), which hashes the bytes, checks every header before its member is written and
    compares the sha256 at the end. Nothing in /work/sub runs before that; a mismatch removes it.

    A miner-side problem (unreachable URL, wrong hash, invalid bundle) writes /work/bundle_error.json and
    ends the job without running anything; the orchestrator reports it to the miner as a failed bundle.
    The archive itself is never stored on the pod. Measured 2026-12-14 on Lium: a 93 GB archive took
    ~78 min to download, hash twice and untar (four passes over a ~110 MB/s disk); one pass takes the
    download's time, 30.4 GB in 5.5 min. In prod (2026-12-28) one connection got ~10 MB/s: a 47 GB bundle
    needed ~80 min, so ranges go over PFETCH_CONNECTIONS connections.
    """
    if not (
        url.startswith("https://") and len(sha256) == 64 and all(c in "0123456789abcdef" for c in sha256)
    ):
        raise ValueError("bundle_url must be https and bundle_sha256 a lowercase hex sha256")
    return (
        _unpack_head()
        + get_fn(max_bytes)
        + f""": > /work/fetch.log
get {shlex.quote(url)} \\
  | python3 /work/inspect_bundle.py - --extract /work/sub --sha256 {sha256} --max-bytes {int(max_bytes)}{_archive_flag(archive_bytes)} \\
    > /work/bundle_info.json 2>/work/inspect.log
ps=("${{PIPESTATUS[@]}}"); rc=${{ps[0]}}; prc=${{ps[1]}}
code=$(cat /work/http_code 2>/dev/null); code=${{code:-000}}
case "$code" in
  2??) if [ "$rc" -eq 63 ]; then fail too_big; fi ;;  # over --max-filesize: the miner's bundle is too big
  408|425|429) infra download "$code" ;;
  4??) fail download ;;
  *) infra download "$code" ;;
esac
{_UNPACK_VERDICT}
"""
    )


def local_unpack_script(sha256: str, archive_bytes: int | None = None) -> str:
    """Pod side: the same one-pass check and unpack for a bundle copied to /work/bundle.tar (scp), which is
    removed after."""
    if not (len(sha256) == 64 and all(c in "0123456789abcdef" for c in sha256)):
        raise ValueError("sha256 must be lowercase hex")
    return (
        _unpack_head()
        + f"""python3 /work/inspect_bundle.py - --extract /work/sub --sha256 {sha256}{_archive_flag(archive_bytes)} < /work/bundle.tar \\
  > /work/bundle_info.json 2>/work/inspect.log
prc=$?; rc=0; code=local
rm -f /work/bundle.tar
{_UNPACK_VERDICT}
"""
    )


#: one ssh call per poll: the job's exit code (empty until it ends) and the stage it is in
POLL_CMD = 'printf "D=%s\\nS=%s\\n" "$(cat /work/DONE 2>/dev/null)" "$(cat /work/STAGE 2>/dev/null)"'
#: the stages whose start begins the miner's own window
RUN_STAGES = ("miner_run", "ours_collect")
#: our own logs of the run, size-capped, copied back with every run (also after a missed deadline)
DIAG_CMD = (
    "mkdir -p /work/diag; for f in STAGES fetch.log inspect.log; do "
    "[ -f /work/$f ] && tail -c 65536 /work/$f > /work/diag/$f; done; "
    "df -B1 --output=avail /work 2>/dev/null | tail -1 > /work/diag/df; true"
)


def _parse_poll(out: str) -> tuple[int | None, str]:
    done, stage = None, ""
    for line in out.splitlines():
        if line.startswith("D=") and line[2:].strip().isdigit():
            done = int(line[2:].strip())
        elif line.startswith("S="):
            stage = line[2:].strip()[:40]
    return done, stage


def stage_timings(diag: Path) -> dict[str, Any]:
    """Seconds spent in each stage (from /work/STAGES) and the download's speed (pfetch's summary)."""
    out: dict[str, Any] = {}
    marks: list[tuple[str, int]] = []
    with contextlib.suppress(OSError):
        for line in (diag / "STAGES").read_text(errors="replace").splitlines()[-50:]:
            name, _, ts = line.strip().partition(" ")
            if ts.isdigit() and name.replace("_", "").isalnum():
                marks.append((name[:40], int(ts)))
    for (name, t), nxt in zip(marks, [*marks[1:], None], strict=False):
        if nxt is not None:
            out[f"{name}_s"] = out.get(f"{name}_s", 0) + max(0, nxt[1] - t)
    if marks:
        out["last_stage"] = marks[-1][0]
    with contextlib.suppress(OSError):
        for line in (diag / "fetch.log").read_text(errors="replace").splitlines():
            if line.startswith("pfetch: rc="):  # the summary line (not the retry notes)
                kv = dict(p.split("=", 1) for p in line[8:].split() if "=" in p)
                out.setdefault("downloads", []).append(
                    {k: kv[k] for k in ("rc", "bytes", "seconds", "MBps", "retries") if k in kv}
                )
    return out


def _brief(timings: dict[str, Any]) -> str:
    parts = [f"{k[:-2]} {v // 60} min" for k, v in timings.items() if k.endswith("_s") and isinstance(v, int)]
    dl = timings.get("downloads") or []
    if dl and dl[0].get("MBps"):
        parts.append(f"download {dl[0]['MBps']} MB/s")
    return f"; {', '.join(parts)}" if parts else ""


@dataclass
class PodJobResult:
    """What came back from the pod. ``status``: ``ok`` (harness ran; outputs may still be partial),
    ``miner_error`` (the bundle could not run: bad download/bundle, killed container) or ``infra_error``
    (our side: no pod, setup failed, lost the pod)."""

    status: str
    reason: str
    outputs: dict[str, str]
    meta: dict[str, Any]
    pod: dict[str, Any]
    cost_usd: float | None
    seconds: float
    log_dir: Path
    #: how long each stage took on the pod and how fast the download went (diagnostics, ours)
    timings: dict[str, Any] = field(default_factory=dict)


def _flat_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """The harness meta the miner's code may have rewritten, kept flat: a few known keys of plain types,
    strings capped. Nothing nested is kept, so storing it can never fail (a deep nesting raised
    RecursionError when the run was saved, which looked like our failure)."""
    out: dict[str, Any] = {}
    errs = meta.get("errors")
    if isinstance(errs, list):
        out["errors"] = [str(x)[:500] for x in errs[:20] if isinstance(x, (str, int, float))] or (
            ["error"] if errs else []
        )
    for k in ("traceback", "stage", "version"):
        if isinstance(meta.get(k), str):
            out[k] = meta[k][:4000]
    for k, v in meta.items():
        if isinstance(k, str) and len(k) <= 40 and isinstance(v, (int, float, bool)) and len(out) < 40:
            out.setdefault(k, v)
    return out


def _read_json(p: Path) -> dict[str, Any]:
    """A JSON object from a file the miner's code may have written: anything malformed reads as empty (the
    run is then classified from what else came back), never an exception that would look like ours."""
    try:
        d = json.loads(p.read_text(errors="replace"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


class _DiskTooSmall(RuntimeError):
    pass


#: the reason of a pod dropped because its disk cannot hold the bundle (the runner rents the next executor)
DISK_SMALL = "pod disk too small"
#: room besides the bundle: the base image's download and its loaded copy (~16 GB at the peak), the
#: harness build, the miner's outputs
DISK_SLACK_BYTES = 16 << 30


def disk_needed(bundle_bytes: int | None, *, stored: bool = False, gzip: bool = True) -> int | None:
    """Free bytes /work needs for a bundle of this size: its unpacked copy (the archive's size for a plain
    tar; up to 2x for a gzip one, which inflates; unknown counts as gzip), the archive itself only when it
    is ``stored`` on the pod first (one copied with scp; a download streams straight into the unpacked copy)
    and slack; None when the size is unknown. A plain 47 GB tar asked 103 GB and found no pod (2026-12-29)."""
    if not bundle_bytes or bundle_bytes <= 0:
        return None
    return ((2 if gzip else 1) + (1 if stored else 0)) * int(bundle_bytes) + DISK_SLACK_BYTES


def bundle_is_gzip(bundle: Path | None = None, url: str | None = None) -> bool:
    """Whether the archive starts with the gzip magic (its first two bytes; for a URL one range request).
    Anything unknown or failed answers True: the larger disk is asked, never too little."""
    try:
        if bundle is not None:
            with open(bundle, "rb") as f:
                return f.read(2) == b"\x1f\x8b"
        if url and url.startswith("https://"):
            import httpx

            r = httpx.get(url, headers={"Range": "bytes=0-1"}, follow_redirects=True, timeout=20)
            if r.status_code in (200, 206):
                return r.content[:2] == b"\x1f\x8b"
    except Exception as e:
        log.info("gzip probe failed (%s): the larger disk is asked", type(e).__name__)
    return True


def scrub_run_dir(workdir: Path) -> None:
    """After a pod run: the period's texts (``in/``) and what the miner's code wrote (``result/``: outputs,
    meta, log) go; the run is kept encrypted by the caller (``SubmissionStore``)."""
    for sub in ("in", "result"):
        shutil.rmtree(Path(workdir) / sub, ignore_errors=True)


def scrub_run_dirs(periods_root: Path) -> None:
    """At the worker's start: ``<periods>/*/submissions/*/run/{in,result}`` left by a killed process."""
    for run in Path(periods_root).glob("*/submissions/*/run"):
        if run.is_dir():
            scrub_run_dir(run)


def run_pod_job(
    items: list[dict[str, Any]],
    *,
    client: LiumClient,
    executor: dict[str, Any],
    ssh_key: Path,
    workdir: Path,
    purpose: str,
    bundle: Path | None = None,
    bundle_url: str | None = None,
    bundle_sha256: str | None = None,
    need_bytes: int | None = None,
    bundle_bytes: int | None = None,
    seed: int = 0,
    time_limit_s: int = 3600,
    max_hours: int = 2,
    gpus: bool = True,
    poll_seconds: int = POLL_SECONDS,
    harness_dir: Path = HARNESS_DIR,
) -> PodJobResult:
    """Rent a fresh pod, run one bundle in the hardened harness, fetch outputs, delete the pod.

    The job runs under ``nohup`` on the pod and is polled, so a dropped ssh connection does not kill a
    one-hour run. Exactly one of ``bundle`` (uploaded with scp) and ``bundle_url`` (downloaded by the pod,
    checked against ``bundle_sha256``) is given. The pod is deleted in ``finally``.
    """
    if (bundle is None) == (bundle_url is None):
        raise ValueError("give exactly one of bundle, bundle_url")
    if bundle is not None:
        # never extract on the orchestrator
        fetch = local_unpack_script(inspect_bundle(bundle).sha256, archive_bytes=Path(bundle).stat().st_size)
    else:
        fetch = fetch_script(bundle_url, bundle_sha256 or "", archive_bytes=bundle_bytes)
    workdir.mkdir(parents=True, exist_ok=True)
    workdir.chmod(0o700)
    for stale in ("result", "pod.json", "bundle_error.json", "infra_error.json", "build.log", "diag"):
        p = workdir / stale  # left by an earlier run in this workdir (a king re-runs in the same one)
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
    (workdir / "in").mkdir(exist_ok=True)
    (workdir / "in" / "items.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items))
    for stale in ("result", "pod.json", "bundle_error.json", "build.log"):
        subprocess.run(["rm", "-rf", str(workdir / stale)], check=True)
    pub = Path(str(ssh_key) + ".pub").read_text().strip()
    t0 = time.time()
    try:
        pod = client.rent(executor, purpose=purpose, ssh_public_key=pub, max_hours=max_hours,
                          template_id=TEMPLATE_DIND)  # fmt: skip
    except Exception as e:
        from humanizer_eval.runner.lium import GuardError, RentRefused

        # 'rent refused': nothing was created (a clear refusal, or our own guard); 'rent failed': a pod
        # may have been created and billed (a timeout, a 5xx), so it counts like any paid attempt
        tag = "rent refused" if isinstance(e, (RentRefused, GuardError)) else "rent failed"
        scrub_run_dir(workdir)
        return PodJobResult("infra_error", f"{tag}: {type(e).__name__}: {e}", {}, {}, {}, None,
                            round(time.time() - t0, 1), workdir)  # fmt: skip
    status, reason, outputs, meta, podinfo = "infra_error", "", {}, {}, {}
    timings: dict[str, Any] = {}
    try:
        live = None
        deadline = time.time() + 900
        while time.time() < deadline:
            live = next((p for p in client.pods() if p["id"] == pod.pod_id), None)
            if live and live.get("status") == "RUNNING" and live.get("ssh_connect_cmd"):
                break
            time.sleep(10)
        else:
            raise RuntimeError("pod not ready in 15 min")
        sess = PodSession(*_ssh_target(live), ssh_key)
        time.sleep(10)
        setup = sess.run(WORKDIR_SETUP, timeout=120)
        free = (setup.stdout or "").strip().splitlines()[-1:] if setup.returncode == 0 else []
        if need_bytes and free and free[0].isdigit() and int(free[0]) < need_bytes:
            # the bundle cannot fit here: no download, the pod is deleted below after minutes, not hours
            raise _DiskTooSmall(f"{DISK_SMALL}: {int(free[0]) / 2**30:.0f} GB free, "
                                f"{need_bytes / 2**30:.0f} GB needed")  # fmt: skip
        sess.put(harness_dir, "/work/harness")  # the humanizer's, or the detector competition's (v5)
        sess.put(workdir / "in", "/work/in")
        if bundle is not None:
            sess.put(bundle, "/work/bundle.tar", timeout=7200)
        sess.put(BUNDLE_PY, "/work/inspect_bundle.py")
        sess.put(PFETCH_PY, "/work/pfetch.py")
        script = fetch + pod_script(seed, time_limit_s, gpus)
        launch = (f"cat > /work/run.sh <<'EOF_JOB'\n{script}\nEOF_JOB\n"
                  # DONE exists before the job: writing it after needs no new inode (the miner's code
                  # could use them all up through /out, and a missing DONE would look like our failure)
                  ": > /work/DONE; : > /work/run.log; : > /work/STAGE; : > /work/STAGES\n"
                  "nohup bash -c 'bash /work/run.sh > /work/run.log 2>&1; echo $? > /work/DONE' "
                  ">/dev/null 2>&1 &")  # fmt: skip
        sess.run(launch, timeout=120)
        done, stage, ssh_failures = None, "", 0
        # two deadlines: our setup (download, unpack, base image, build) gets SETUP_SECONDS from the launch;
        # the miner's run gets its own full window from the moment we see it start, whatever our setup took
        # (the limit is the same for everyone). Neither can be missed by the miner's code: missing one is ours.
        run_window = time_limit_s + KILL_GRACE_S + OVER_LIMIT_SLACK_S + COLLECT_SECONDS
        setup_deadline, run_deadline = time.time() + SETUP_SECONDS, None
        while True:
            deadline = run_deadline if run_deadline is not None else setup_deadline
            left = deadline - time.time()
            if left <= 0:
                break
            time.sleep(min(poll_seconds, left))
            try:
                r = sess.run(POLL_CMD, timeout=120)
                if r.returncode == 255:  # ssh itself failed (refused, reset): the pod may be gone
                    raise subprocess.TimeoutExpired("ssh", 120)
                ssh_failures = 0
            except subprocess.TimeoutExpired:
                ssh_failures += 1
                if ssh_failures >= 10:
                    raise RuntimeError("lost the pod (ssh failed 10 times in a row)") from None
                continue
            got_done, got_stage = _parse_poll(r.stdout or "")
            stage = got_stage or stage
            if got_done is not None:
                done = got_done
                break
            if run_deadline is None and stage in RUN_STAGES:
                # seen at most a poll after it started (later only past failed polls): bounded by the setup
                # deadline, so the job always ends inside the pod's lifetime
                run_deadline = min(time.time(), setup_deadline) + run_window
        if done is None:  # past the deadline: in whose stage?
            with contextlib.suppress(Exception):
                stage = sess.run("cat /work/STAGE 2>/dev/null || true", timeout=60).stdout.strip() or stage
        with contextlib.suppress(Exception):  # diagnostics only: never fails a run
            sess.run(DIAG_CMD, timeout=60)
            sess.get("/work/diag", workdir)
            timings = stage_timings(workdir / "diag")
            log.info("pod %s (%s): %s", pod.pod_id, purpose, json.dumps(timings, sort_keys=True))
        for remote in ("/work/result", "/work/pod.json", "/work/bundle_error.json", "/work/infra_error.json",
                       "/work/build.log"):  # fmt: skip
            # absent files are part of the classification below; a failed copy is tried again (ours)
            for attempt in range(3):
                try:
                    sess.get(remote, workdir)
                    break
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                    if attempt < 2:
                        time.sleep(5)
        out_dir = workdir / "result"
        berr = _read_json(workdir / "bundle_error.json")
        ierr = _read_json(workdir / "infra_error.json")
        meta = _flat_meta(_read_json(out_dir / "meta.json"))
        podinfo = _read_json(workdir / "pod.json")
        # every file here was written by the miner's code: whatever it holds is the miner's, never a crash
        raw = (out_dir / "outputs.jsonl").read_bytes() if (out_dir / "outputs.jsonl").exists() else b""
        for line in raw.decode("utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except (ValueError, RecursionError):  # anything the miner wrote: skipped, never a crash of ours
                continue
            if isinstance(row, dict) and isinstance(row.get("id"), str) and isinstance(row.get("text"), str):
                # lone surrogates (valid JSON escapes, invalid text) would crash the judges' requests
                text = row["text"][:20000].encode("utf-8", errors="replace").decode("utf-8")
                outputs[row["id"]] = text
        if done is None:
            status, reason = (
                "infra_error",
                f"job did not finish in time (stage {stage or '?'}{_brief(timings)})",
            )
        elif ierr:  # the download, the disk, docker or the GPU failed on our side: nothing charged, retried
            status, reason = "infra_error", f"pod: {ierr.get('error')} (http {ierr.get('http', '-')})"
        elif berr:
            status, reason = "miner_error", f"bundle: {berr.get('error', 'invalid')}"
        elif not out_dir.exists():  # it ran (no bundle error): /work/result not copied back is our transfer
            status, reason = "infra_error", "result copy failed"
        elif podinfo and podinfo.get("started") is False:  # docker never started the container: ours
            head = (out_dir / "run.log").read_bytes()[:300] if (out_dir / "run.log").exists() else b""
            status = "infra_error"
            reason = f"pod: container did not start (exit {podinfo.get('exit')}): {head.decode('utf-8', 'replace')}"
        elif podinfo and podinfo.get("killed_at_limit"):  # the bundle ran past its limit: scored as it is
            status, reason = "miner_error", f"time limit exceeded: killed after {podinfo.get('seconds')} s"
        elif meta or outputs:  # outputs came back (a malformed meta.json reads as empty): scored as they are
            status = "miner_error" if meta.get("errors") and not outputs else "ok"
            reason = "entrypoint failed" if meta.get("errors") else ""
        elif podinfo:
            status, reason = "miner_error", f"container ended without results (exit {podinfo.get('exit')})"
        else:
            status, reason = "infra_error", f"setup failed (job exit {done})"
    except _DiskTooSmall as e:
        status, reason = "infra_error", str(e)
    except Exception as e:
        status, reason = "infra_error", f"{type(e).__name__}: {e}"
    finally:
        # a failed delete must not throw away a finished run: Lium removes the pod at its scheduled time
        # anyway, and the next rent reconciles our registry with the pods that still exist
        cost = None
        for attempt in range(3):  # a pod left running costs money and a rent slot: tried again
            try:
                cost = client.delete(pod.pod_id).actual_usd
                break
            except Exception as e:
                if attempt == 2:
                    log.error("pod %s not deleted (%s: %s); the next rent deletes it", pod.pod_id,
                              type(e).__name__, e)  # fmt: skip
                    with contextlib.suppress(Exception):
                        client.mark_delete_failed(pod.pod_id)
                else:
                    time.sleep(5)
        scrub_run_dir(workdir)  # outputs, meta and podinfo are read above; no plaintext stays on disk
    return PodJobResult(status, reason, outputs, meta, podinfo, cost, round(time.time() - t0, 1),
                        workdir, timings)  # fmt: skip


@dataclass
class RunResult:
    outputs: dict[str, str]
    meta: dict[str, Any]
    pod: dict[str, Any]
    cost_usd: float | None
    seconds: float


def run_on_lium(
    bundle: Path,
    items: list[dict[str, Any]],
    *,
    client: LiumClient,
    executor: dict[str, Any],
    ssh_key: Path,
    workdir: Path,
    seed: int = 0,
    time_limit_s: int = 3600,
    max_hours: int = 1,
    gpus: bool = True,
) -> RunResult:
    """Local bundle on a fresh pod (kept for the e2e scripts); raises on anything but a clean run."""
    info = inspect_bundle(bundle)
    r = run_pod_job(items, client=client, executor=executor, ssh_key=ssh_key, workdir=workdir,
                    purpose=f"eval-{info.manifest.name}", bundle=bundle, seed=seed, time_limit_s=time_limit_s,
                    max_hours=max_hours, gpus=gpus)  # fmt: skip
    if r.status != "ok":
        raise RuntimeError(f"{r.status}: {r.reason}")
    return RunResult(r.outputs, r.meta, r.pod, r.cost_usd, r.seconds)
