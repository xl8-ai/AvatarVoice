"""Start AvatarVoice on tinygrad: the model services, tinygrad's LLM server, and AvatarVoice's web server
(AF_BACKEND=tinygrad). Opt-in only: the normal `avatarvoice` command and the MLX/CUDA backends don't use any of this.
Ctrl-C stops everything. See tinygrad_backend/README.md for setup.

  uv run python -m tinygrad_backend.launch --profile metal           # everything on the Mac's GPU
  uv run python -m tinygrad_backend.launch --profile nvidia          # everything on an RTX 5090 eGPU (macOS), one process
  uv run python -m tinygrad_backend.launch --profile gpu --dev AMD   # any other tinygrad device: AMD, NV or CUDA on
                                                                     # Linux, ... Untested beyond --dev METAL on the Mac.

Run it with AvatarVoice's own Python (`uv run`): that runs the web server. The tinygrad side runs in a separate
environment, tinygrad_backend/.venv (`uv sync --project tinygrad_backend`), so AvatarVoice's dependencies are untouched.

Environment (defaults in brackets):
  AF_TINYGRAD_PYTHON      Python with tinygrad master and the ports' dependencies [tinygrad_backend/.venv/bin/python]
  AF_TINYGRAD_NV_PYTHON   Python with tinygrad 33cd373a, for the macOS eGPU [~/.venvs/tinygrad-egpu/bin/python]
  AF_TINYGRAD_MODELS      directory holding the model ports (parakeet-tinygrad, ...) [AvatarVoice's parent directory]
  AF_TINYGRAD_LLM_GGUF    Qwen3-4B-Instruct-2507 GGUF [Q4_0 from unsloth, downloaded; a writable copy for the eGPU]
  AF_TINYGRAD_PRETRAINED  AvatarForcing weights dir [avatarforcing/pretrained_dir; a writable copy for the eGPU]
  AF_TINYGRAD_PORT        web port [8082]
"""
from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]   # the AvatarVoice checkout
sys.stdout.reconfigure(line_buffering=True)   # progress lines reach a log as they happen
LOGS = ROOT / "logs"
SERVER_PY = sys.executable   # AvatarVoice's own environment: the web server
TG_PY = os.environ.get("AF_TINYGRAD_PYTHON", str(ROOT / "tinygrad_backend" / ".venv" / "bin" / "python"))  # tinygrad master
NV_PY = os.environ.get("AF_TINYGRAD_NV_PYTHON", str(pathlib.Path.home() / ".venvs" / "tinygrad-egpu" / "bin" / "python"))
GGUF = ("unsloth/Qwen3-4B-Instruct-2507-GGUF", "Qwen3-4B-Instruct-2507-Q4_0.gguf")


def writable_copy(src: pathlib.Path, dst: pathlib.Path) -> pathlib.Path:
  """The eGPU's tinygrad opens weight files read-write: give it a copy outside the read-only HF cache."""
  if not dst.exists():
    print(f"  copying {src.name} -> {dst} (the eGPU's tinygrad opens weights read-write)")
    if src.is_dir(): shutil.copytree(src, dst, symlinks=False)
    else: shutil.copyfile(src, dst)
  return dst


def writable_dir_of(files: list[str]) -> pathlib.Path:
  """phonon-31m-en's files, copied to a writable directory (for the eGPU's tinygrad)."""
  from huggingface_hub import hf_hub_download
  d = pathlib.Path("/tmp/phonon_w"); d.mkdir(exist_ok=True)
  for f in files: writable_copy(pathlib.Path(hf_hub_download("gradium/phonon-31m-en", f)).resolve(), d / f)
  return d


def env_for(device: str, dev: str = "") -> dict:
  """device: "metal", "nv" (the macOS eGPU) or "gpu" (DEV=dev, any other tinygrad device)."""
  env = {**os.environ, "PYTHONPATH": str(ROOT)}
  if device == "nv":   # the RTX 5090 over Thunderbolt: nvcc via a Docker shim on PATH, and service.py's eGPU workarounds
    env.update(DEV="NV:CC", AF_TINYGRAD_EGPU="1", PATH=f"{pathlib.Path.home()}/.local/bin:/usr/local/bin:{env['PATH']}")
  elif device == "gpu":
    env["DEV"] = dev
    # tinygrad also opens its CPU device for host-side work; on macOS that needs clang (no LLVM library by default)
    if sys.platform == "darwin": env["HCQ_RUNTIME_DEV"] = "CPU:CLANG"
  else:
    env.pop("DEV", None); env["HCQ_RUNTIME_DEV"] = "CPU:CLANG"
  return env


PROFILES = {
  # service name -> (models, device)
  # several processes on Metal (any number can share the Mac's GPU); the LLM is tinygrad.llm's own server process
  "metal": {"speech": ("stt,turn,tts", "metal"), "avatar": ("face,feats,avatar", "metal"), "llm": (None, "metal")},
  # everything on the 5090, in ONE process: TinyGPU lets only one process open the eGPU (and the LLM server runs on a
  # thread inside it); nv_slab.py lifts the ~6-graph-per-process limit
  "nvidia": {"all": ("llm,stt,turn,tts,face,feats,avatar", "nv")},
  # any other device (--dev AMD, NV, CUDA, ...): the Mac's layout, since a GPU in a normal machine can be shared by
  # several processes; none of the eGPU workarounds
  "gpu": {"speech": ("stt,turn,tts", "gpu"), "avatar": ("face,feats,avatar", "gpu"), "llm": (None, "gpu")},
}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--profile", choices=PROFILES, default="metal")
  ap.add_argument("--port", type=int, default=int(os.environ.get("AF_TINYGRAD_PORT", 8082)))
  ap.add_argument("--llm-port", type=int, default=8000)
  ap.add_argument("--dev", default="AMD", help="tinygrad device for --profile gpu (AMD, NV, CUDA, METAL, ...)")
  a = ap.parse_args()
  LOGS.mkdir(exist_ok=True)
  prof = PROFILES[a.profile]
  procs: list[tuple[str, subprocess.Popen]] = []

  def start(name, cmd, env):
    name = f"tinygrad-{name}"   # never clobber the MLX/CUDA backends' logs
    log = open(LOGS / f"{name}.log", "w")
    print(f"starting {name}: logs/{name}.log")
    # own process group: stopping a service also stops its BEAM-search worker pool (otherwise orphaned)
    procs.append((name, subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True)))

  def stop(*_):
    print("\nstopping")
    for _, p in reversed(procs):
      try: os.killpg(p.pid, signal.SIGTERM)
      except ProcessLookupError: pass
    for _, p in procs:
      try: p.wait(10)
      except subprocess.TimeoutExpired:
        try: os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError: pass
    sys.exit(0)
  signal.signal(signal.SIGINT, stop); signal.signal(signal.SIGTERM, stop)

  gguf = os.environ.get("AF_TINYGRAD_LLM_GGUF")
  if gguf is None:
    from huggingface_hub import hf_hub_download
    gguf = hf_hub_download(*GGUF)
  pretrained = pathlib.Path(os.environ.get("AF_TINYGRAD_PRETRAINED", ROOT / "avatarforcing" / "pretrained_dir"))
  for py in {NV_PY if dev == "nv" else TG_PY for _, (_, dev) in prof.items()}:
    if not os.path.exists(py):
      sys.exit(f"no tinygrad environment at {py}: see tinygrad_backend/README.md (or set AF_TINYGRAD_PYTHON / AF_TINYGRAD_NV_PYTHON)")

  # the LLM as its own process (metal profile): tinygrad's own OpenAI-compatible server
  if "llm" in prof:
    start("llm", [TG_PY, "-m", "tinygrad.llm", "--model", gguf, "--serve", str(a.llm_port), "--max_context", "4096"],
          {**env_for(prof["llm"][1], a.dev), "JITBEAM": "2"})

  # model services
  sockets = {}
  for svc, (models, dev) in prof.items():
    if svc == "llm": continue
    env = {**env_for(dev, a.dev), "AF_TINYGRAD_PRETRAINED": str(pretrained), "AF_TINYGRAD_LLM_GGUF": gguf, "AF_TINYGRAD_LLM_PORT": str(a.llm_port)}
    if dev == "nv":   # the eGPU's tinygrad opens weight files read-write: writable copies outside the HF cache
      from huggingface_hub import hf_hub_download
      ms = models.split(",")
      if "avatar" in ms or "feats" in ms: env["AF_TINYGRAD_PRETRAINED"] = str(writable_copy(pretrained, pathlib.Path("/tmp/af_pretrained")))
      if "llm" in ms: env["AF_TINYGRAD_LLM_GGUF"] = str(writable_copy(pathlib.Path(gguf).resolve(), pathlib.Path("/tmp/qwen3-4b-q4_0.gguf")))
      if "face" in ms:
        s3fd = pathlib.Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "s3fd-619a316812.pth"
        env["S3FD_WEIGHTS"] = str(writable_copy(s3fd, pathlib.Path("/tmp/s3fd.pth")))
      if "turn" in ms:
        env["SMART_TURN_ONNX"] = str(writable_copy(pathlib.Path(hf_hub_download("pipecat-ai/smart-turn-v3", "smart-turn-v3.2-gpu.onnx")).resolve(),
                                                   pathlib.Path("/tmp/smart-turn-v3.2-gpu.onnx")))
      if "stt" in ms:
        env["PARAKEET_NEMO"] = str(writable_copy(pathlib.Path(hf_hub_download("nvidia/parakeet-tdt-0.6b-v2", "parakeet-tdt-0.6b-v2.nemo")).resolve(),
                                                 pathlib.Path("/tmp/pk/parakeet-tdt-0.6b-v2.nemo")))
      if "tts" in ms: env["PHONON_DIR"] = str(writable_dir_of(["model.safetensors", "default-voice.safetensors", "tokenizer.5.0.0.json", "config.json"]))
    sock = f"/tmp/avatarvoice-tg-{svc}.sock"
    if os.path.exists(sock): os.unlink(sock)   # stale from an earlier run
    for m in models.split(","): sockets[m] = sock
    start(f"svc-{svc}", [NV_PY if dev == "nv" else TG_PY, "-m", "tinygrad_backend.service", "--models", models, "--socket", sock], env)

  # AvatarVoice's web server (no tinygrad in it; it writes logs/server.log itself): waits for every service's warm-up
  env = {**os.environ, "PYTHONPATH": str(ROOT), "AF_BACKEND": "tinygrad", "AF_LLM_BASE_URL": f"http://localhost:{a.llm_port}/v1",
         **{f"AF_TINYGRAD_{k.upper()}_SOCK": v for k, v in sockets.items()}}
  start("server", [SERVER_PY, "-m", "voicechat.server", "--port", str(a.port)], env)

  print(f"profile {a.profile}{f' (DEV={a.dev})' if a.profile == 'gpu' else ''}: warming up (first run on a machine: kernel search, several minutes)...")
  t0 = time.time()
  while True:
    for name, p in procs:
      if p.poll() is not None:
        print(f"{name} exited with code {p.returncode}; see logs/{name}.log"); stop()
    try:
      urllib.request.urlopen(f"http://localhost:{a.port}/avatars", timeout=1); break
    except Exception: time.sleep(2)
  # warm the LLM's prefill/decode graphs with two short chats (its own warm-up covers decode only: the first real
  # reply otherwise pays a prefill compile, 1.4 s measured)
  import json
  for msgs in ([{"role": "user", "content": "Hi!"}],
               [{"role": "system", "content": "You are a voice-chat assistant. Reply briefly."},
                {"role": "user", "content": "Tell me something interesting about the ocean, in two sentences."}]):
    for _ in range(2):
      req = urllib.request.Request(f"http://localhost:{a.llm_port}/v1/chat/completions", method="POST",
                                   headers={"Content-Type": "application/json"},
                                   data=json.dumps({"model": "warmup", "messages": msgs, "max_tokens": 16}).encode())
      for _attempt in range(600):
        try: urllib.request.urlopen(req, timeout=600).read(); break
        except Exception: time.sleep(2)
  print(f"ready in {time.time() - t0:.0f} s: open http://localhost:{a.port}")
  while True:
    time.sleep(1)
    for name, p in procs:
      if p.poll() is not None: print(f"{name} exited with code {p.returncode}; see logs/{name}.log"); stop()


if __name__ == "__main__":
  main()
