"""A tinygrad model service for AvatarVoice: one process hosting some of the tinygrad models, served over a Unix socket.

  python -m tinygrad_backend.service --models stt,turn,tts --socket /tmp/avatarvoice-tg-speech.sock
  python -m tinygrad_backend.service --models avatar --socket /tmp/avatarvoice-tg-avatar.sock

Which models share a process, and which GPU each process uses (DEV=METAL, DEV=AMD, ..., or DEV=NV:CC with
AF_TINYGRAD_EGPU=1 for the macOS eGPU, and the matching tinygrad version's Python), is the launcher's choice. Every
model warms up (kernel search + graph capture) before the socket opens, so the first real request is fast.

The model ports are checkouts next to AvatarVoice (../parakeet-tinygrad etc.), put on sys.path below; set
AF_TINYGRAD_MODELS to override their parent directory. AvatarForcing's weights: AvatarVoice's
avatarforcing/pretrained_dir, or AF_TINYGRAD_PRETRAINED.
"""
from __future__ import annotations

import argparse
import contextlib
import logging
import os
import pathlib
import sys
import time

APP = pathlib.Path(__file__).resolve().parents[1]   # the AvatarVoice checkout
ROOT = pathlib.Path(os.environ.get("AF_TINYGRAD_MODELS", APP.parent))
PRETRAINED = os.environ.get("AF_TINYGRAD_PRETRAINED", str(APP / "avatarforcing" / "pretrained_dir"))
for repo in ("parakeet-tinygrad", "phonon-tinygrad", "turn-tinygrad", "avatarforcing-tinygrad", "s3fd-tinygrad"):
  sys.path.insert(0, str(ROOT / repo))
if sys.platform == "darwin": os.environ.setdefault("HCQ_RUNTIME_DEV", "CPU:CLANG")
os.environ.setdefault("WINO", "1")       # AvatarForcing's decoder and S3FD are mostly 3x3 convs
os.environ.setdefault("JITBEAM", "2")
EGPU = os.environ.get("AF_TINYGRAD_EGPU") == "1"   # the RTX 5090 over Thunderbolt on macOS (launcher's nvidia profile)

import numpy as np  # noqa: E402

log = logging.getLogger("tinygrad_backend.service")


@contextlib.contextmanager
def no_beam():
  """Capture graphs without kernel search. tinygrad master has JITBEAM/BEAM context variables; the eGPU's older
  tinygrad reads JITBEAM with getenv in engine/jit.py, so override that lookup for the duration."""
  from tinygrad.helpers import Context, ContextVar
  import tinygrad.engine.jit as jit
  keys = {k: 0 for k in ("JITBEAM", "BEAM") if k in ContextVar._cache}
  orig = getattr(jit, "getenv", None)
  if orig is not None: jit.getenv = lambda key, default=0: 0 if key == "JITBEAM" else orig(key, default)
  try:
    with Context(**keys): yield
  finally:
    if orig is not None: jit.getenv = orig


def gc_quiet():
  """Freeze what exists after warm-up so the cyclic GC doesn't walk tinygrad's graphs mid-stream (100-500 ms stalls
  in avatarforcing-tinygrad). Collection still runs, over new objects only."""
  import gc
  gc.collect(); gc.freeze()


# ------------------------------------------------------------------------------------------------------- speech side

def load_stt():
  import parakeet_tinygrad  # noqa: F401
  from parakeet_tinygrad import model as pm
  model, vocab = pm.ParakeetTDT.from_pretrained()
  t0 = time.perf_counter()
  if pm.SYMBOLIC:   # one graph for every length (tinygrad master)
    for s in (1.0, 3.0): model.transcribe(np.zeros(int(16000 * s), np.float32), vocab)
  else:             # the eGPU's tinygrad has no symbolic shapes: one graph per 2 s bucket, warm them all
    max_s = int(os.environ.get("AF_TINYGRAD_MAX_UTTERANCE_S", "20"))
    for s in range(2, max_s + 1, 2):
      for _ in range(3): model.transcribe(np.zeros(16000 * s - 800, np.float32), vocab)
  log.info(f"stt warm in {time.perf_counter() - t0:.1f} s")
  return {"transcribe": lambda pcm: model.transcribe(np.asarray(pcm, np.float32), vocab).strip()}


def load_tts():
  import phonon_tinygrad  # noqa: F401
  from tinygrad import dtypes
  from phonon_tinygrad.tts import PhononTTS
  tts = PhononTTS(dtype=dtypes.half)
  # Graphs are per (KV-cache size, prompt padded to 64 tokens): warm every bucket a voice-chat phrase can hit, or the
  # first phrase of a new length captures graphs mid-conversation (2.5 s for the first chunk, measured). Each graph
  # needs 3 calls (eager, capture, replay). Phrases are short (AvatarVoice flushes at punctuation); up to ~300 tokens.
  from phonon_tinygrad.tts import CACHE_SIZES, FRAME_RATE, PREFILL_PAD
  import math
  t0, seen = time.perf_counter(), set()
  for n_words in range(1, 160):
    text = " ".join(["word"] * n_words) + "."
    ids, _, cap = tts.prompt(text, 125)
    P = -(-ids.shape[1] // PREFILL_PAD) * PREFILL_PAD
    key = (P, next(c for c in CACHE_SIZES if c >= P + cap + 1))
    if key in seen: continue
    seen.add(key)
    for _ in range(3): list(tts.stream(text, "Harper", max_frames=16))
  for _ in range(3): list(tts.stream("Warming up the voice, all chunk sizes.", "Miles", max_frames=15))  # decoder chunks 2+4+8+1
  log.info(f"tts warm in {time.perf_counter() - t0:.1f} s ({len(seen)} prompt/cache buckets: {sorted(seen)})")

  def stream(text: str, voice: str = "Harper", temperature: float = 0.3):
    for chunk in tts.stream(text, voice, temperature=temperature): yield chunk.astype(np.float32)
  return {"tts": stream}


def load_turn():
  import turn_tinygrad  # noqa: F401
  from turn_tinygrad.silero import SileroVAD
  from turn_tinygrad.smart_turn import SmartTurn
  vad, st = SileroVAD(), SmartTurn()
  for _ in range(4): vad(np.zeros(512, np.float32)); st(np.zeros(16000, np.float32))
  vad.reset()
  return {"vad": vad, "vad_reset": vad.reset, "smart_turn": st}


# ------------------------------------------------------------------------------------------------------- avatar side

class AvatarService:
  """AvatarForcing state lives here: the reference portrait, the diffusion KV caches, the last latents. The web
  server's avatar worker sends features and noise, and gets back uint8 frames."""

  def __init__(self, pretrained: str, nfe: int):
    import avatarforcing_tinygrad  # noqa: F401
    from avatarforcing_tinygrad.pipeline import AvatarPipeline
    self.pipe = AvatarPipeline(pretrained, nfe=nfe)
    self.x = None

  def set_reference(self, face512: np.ndarray) -> None: self.pipe.set_reference(np.ascontiguousarray(face512, np.uint8))


  def prime(self, feats: np.ndarray, noise: np.ndarray) -> None:
    """feats (50, 512), noise (50, 512): a fresh primer; the 50 latents stay here."""
    from tinygrad import Tensor
    self.x = self.pipe.sampler.prime(Tensor(feats[None].astype(np.float32)), self.pipe.r_s, Tensor(noise[None].astype(np.float32)))
    self.x.realize()

  def step(self, feats: np.ndarray, noise: np.ndarray, start_pos: int) -> np.ndarray:
    """feats (12, 512): 2 overlap + 10 new frames; noise (10, 512) -> (10, 512, 512, 3) uint8 frames."""
    from tinygrad import Tensor
    self.x = self.pipe.sampler.step(Tensor(feats[None].astype(np.float32)), self.pipe.r_s, self.x,
                                    Tensor(noise[None].astype(np.float32)), start_pos)
    return self.pipe.decode(self.x[:, 2:])

  def warmup(self, face512: np.ndarray) -> None:
    t0 = time.perf_counter()
    self.set_reference(face512)
    rng = np.random.default_rng(0)
    feats = rng.standard_normal((100, 512)).astype(np.float32) * 0.1
    for _ in range(3):
      self.prime(feats[:50], rng.standard_normal((50, 512)).astype(np.float32))
      for b in range(3):
        t = 50 + 10 * b
        self.step(feats[t - 2:t + 10], rng.standard_normal((10, 512)).astype(np.float32), t - 2)
    log.info(f"avatar warm in {time.perf_counter() - t0:.1f} s")


def load_avatar():
  from PIL import Image
  svc = AvatarService(PRETRAINED, nfe=int(os.environ.get("AF_TINYGRAD_NFE", "6")))
  # warm-up face: the portrait resized (the real crop comes from the face service at session start)
  svc.warmup(np.array(Image.open(APP / "data" / "rumi.jpg").convert("RGB").resize((512, 512))))
  return {"set_reference": svc.set_reference, "prime": svc.prime, "step": svc.step}


def load_feats():
  """wav2vec2 + AvatarForcing's audio projection, per TTS phrase. Padded + masked into 2 s buckets (exact features,
  one captured graph per bucket): eagerly, every new phrase length compiled new kernels (1.7-3.3 s, measured)."""
  import avatarforcing_tinygrad  # noqa: F401
  from avatarforcing_tinygrad.audio import load_audio_encoder
  from avatarforcing_tinygrad.flow import FlowTransformer
  from avatarforcing_tinygrad.weights import load_flow
  pre = pathlib.Path(PRETRAINED)
  enc = load_audio_encoder(pre / "wav2vec2-base-960h", load_flow(FlowTransformer(), pre / "flow_transformer.pth"))
  t0 = time.perf_counter()
  # 2 s buckets: half the graphs (and first-run kernel searches) of 1 s ones; the masking makes padding free
  max_s, bucket = int(os.environ.get("AF_TINYGRAD_MAX_PHRASE_S", "12")), 50
  # On the eGPU, kernel search for six wav2vec buckets takes over an hour (each candidate compiled with nvcc in Docker
  # and timed over Thunderbolt); unsearched kernels cost tens of ms per phrase. AF_TINYGRAD_FEATS_BEAM=1 to search anyway.
  search = os.environ.get("AF_TINYGRAD_FEATS_BEAM", "0" if EGPU else "1") == "1"
  ctx = contextlib.nullcontext if search else no_beam

  def feats(pcm16k):
    with ctx(): return enc.bucketed(np.asarray(pcm16k, np.float32), normalize=False, bucket_frames=bucket)
  for secs in range(2, max_s + 1, 2):   # every bucket: eager, capture, replay
    for _ in range(3): feats(np.zeros(secs * 16000, np.float32) + 1e-4)
    log.info(f"feats bucket {secs} s warm ({time.perf_counter() - t0:.0f} s)")
  log.info(f"feats warm in {time.perf_counter() - t0:.1f} s ({max_s // 2} two-second buckets, kernel search {'on' if search else 'off'})")
  return {"audio_features": feats}


def load_face():
  """S3FD (s3fd-tinygrad) + AvatarForcing's portrait crop. Runs once per portrait."""
  import s3fd_tinygrad  # noqa: F401
  from tinygrad import dtypes
  from s3fd_tinygrad.model import S3FD
  from PIL import Image
  det = S3FD(dtype=dtypes.half)

  def crop_face(rgb: np.ndarray, pad_ratio: float = 1.0, size: int = 512) -> np.ndarray:
      """AvatarForcing's DataProcessor.preprocess_face: S3FD at 360p (score > 0.95), a square crop around the face
      padded by pad_ratio, resized to size x size."""
      import cv2
      h, w = rgb.shape[:2]
      mult = 360.0 / h
      small = cv2.resize(rgb, (0, 0), fx=mult, fy=mult, interpolation=cv2.INTER_AREA if mult < 1 else cv2.INTER_CUBIC)
      boxes = [b for b in det.detect(small) if b[4] > 0.95]
      if not len(boxes): raise ValueError("no face found in the portrait")
      x1, y1, x2, y2 = (int(v / mult) for v in boxes[0][:4])
      bs = int(max((y2 - y1) // 2, (x2 - x1) // 2) * (1 + pad_ratio))
      my, mx = (y1 + y2) // 2, (x1 + x2) // 2
      x1, y1, x2, y2 = max(mx - bs, 0), max(my - bs, 0), min(mx + bs, w), min(my + bs, h)
      mx, my, bs = x1 + (x2 - x1) // 2, y1 + (y2 - y1) // 2, min(x2 - x1, y2 - y1) // 2
      face = rgb[my - bs:my + bs, mx - bs:mx + bs]
      return cv2.resize(face, (size, size), interpolation=cv2.INTER_AREA if mult < 1 else cv2.INTER_CUBIC)
  # S3FD runs once per portrait: kernel search (JITBEAM) buys nothing there, and on the eGPU a new shape's search
  # takes an hour. Its graphs are captured without it.
  plain = crop_face

  def crop_face(rgb, pad_ratio: float = 1.0, size: int = 512):
    with no_beam(): return plain(rgb, pad_ratio, size)
  t0 = time.perf_counter()
  portrait = np.array(Image.open(APP / "data" / "rumi.jpg").convert("RGB"))
  for _ in range(3): crop_face(portrait)   # the catalog portraits are 512x512 -> S3FD at 360x360
  log.info(f"face warm in {time.perf_counter() - t0:.1f} s")
  return {"crop_face": crop_face}


def load_llm():
  """tinygrad's own OpenAI-compatible LLM server, hosted on a thread in this process. On the eGPU only one process can
  open the GPU (TinyGPU's lock file), so the LLM can't be its own process there. Every token step takes GPU_LOCK, so
  avatar blocks, TTS chunks and VAD calls interleave between tokens."""
  import json
  import threading
  from tinygrad.llm.cli import FallbackTemplate
  from tinygrad.llm.model import Transformer
  from tinygrad.llm.serve import LLMServer
  try: from tinygrad.llm.tokenizer import SimpleTokenizer
  except ImportError: from tinygrad.llm.cli import SimpleTokenizer   # older tinygrad (the eGPU's) keeps it in cli.py
  from tinygrad_backend.rpc import GPU_LOCK
  gguf = os.environ["AF_TINYGRAD_LLM_GGUF"]
  model, kv = Transformer.from_gguf(gguf, int(os.environ.get("AF_TINYGRAD_LLM_CONTEXT", "4096")))
  tok = SimpleTokenizer.from_gguf_kv(kv)
  template = FallbackTemplate(tok)
  if (ct := kv.get("tokenizer.chat_template")) is not None:
    import jinja2
    env = jinja2.Environment()
    env.filters["tojson"] = lambda obj, **kw: json.dumps(obj, **kw)
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(RuntimeError(msg))
    env.globals["strftime_now"] = lambda fmt: time.strftime(fmt)
    env.globals["bos_token"] = tok.decode([tok.bos_id]) if tok.bos_id is not None else ""
    env.globals["eos_token"] = tok.decode([tok.eos_id])
    template = env.from_string(ct)
  generate = model.generate

  def locked_generate(*a, **kw):
    g = generate(*a, **kw)
    while True:
      with GPU_LOCK:
        try: t = next(g)
        except StopIteration: return
      yield t
  model.generate = locked_generate
  with GPU_LOCK: model.warmup()
  port = int(os.environ.get("AF_TINYGRAD_LLM_PORT", "8000"))
  server = LLMServer(("", port), model, kv.get("general.name") or "qwen3", tok, template)
  threading.Thread(target=server.serve_forever, daemon=True, name="llm-server").start()
  log.info(f"llm server on :{port} (in-process)")
  return {}


LOADERS = {"llm": load_llm, "stt": load_stt, "tts": load_tts, "turn": load_turn, "avatar": load_avatar, "face": load_face, "feats": load_feats}

if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--models", required=True, help=f"comma-separated: {','.join(LOADERS)}")
  ap.add_argument("--socket", required=True)
  a = ap.parse_args()
  logging.basicConfig(level=logging.INFO, format=f"%(asctime)s %(levelname)s [{a.models}] %(message)s")
  nv = EGPU
  if nv:   # the eGPU workarounds (see nv_slab.py): before and after the device opens
    from tinygrad_backend import nv_slab
    nv_slab.shrink_staging()
  from tinygrad import Device
  Device[Device.DEFAULT]
  if nv: nv_slab.install()
  methods = {"ping": lambda: Device.DEFAULT}
  for m in a.models.split(","):
    t0 = time.perf_counter()
    methods.update(LOADERS[m]())
    log.info(f"{m} ready on {Device.DEFAULT} in {time.perf_counter() - t0:.1f} s")
  gc_quiet()
  from tinygrad_backend.rpc import serve
  serve(a.socket, methods, ready_msg=f"tinygrad service [{a.models}] listening on {a.socket} ({Device.DEFAULT})")
