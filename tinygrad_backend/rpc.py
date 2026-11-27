"""Minimal RPC between the web server (voicechat/server.py, AF_BACKEND=tinygrad) and its model services.

Each model service is its own process (own tinygrad state, own captured graphs; on the eGPU's older tinygrad a
process can hold only ~6 graphs), serving requests over a Unix socket with `multiprocessing.connection` (pickled
numpy arrays, no extra dependencies). Calls are serialised per service: a service runs one model call at a time (tinygrad is driven by one thread at a
time), which is also what a single GPU queue does anyway. Streams take the lock per item, so short calls (a VAD
chunk) interleave with long streams (a TTS phrase).

  # service side
  serve("/tmp/avatarvoice-tg-speech.sock", {"transcribe": stt.transcribe, "tts": tts_stream_generator, ...})
  # client side
  c = Client("/tmp/avatarvoice-tg-speech.sock"); text = c.call("transcribe", pcm)
  for chunk in c.stream("tts", "Hello there."): ...
"""
from __future__ import annotations

import inspect
import logging
import os
import threading
import time
import traceback
from multiprocessing.connection import Client as _Client, Listener

log = logging.getLogger("tinygrad_backend.rpc")
AUTH = b"avatarvoice-tinygrad"


# One lock per process around every tinygrad call: tinygrad is driven by one thread at a time. Model code hosted
# outside serve() (the in-process LLM server on the eGPU) takes it too.
GPU_LOCK = threading.RLock()   # re-entrant: model code wrapped to take it may be called by code that already holds it


class RemoteError(RuntimeError):
  pass


def serve(address: str, methods: dict, ready_msg: str = "") -> None:
  """Serve `methods` forever, one connection per client thread; calls run under one lock (one GPU queue).
  A method that returns a generator streams: each item is sent as it's produced, then an end marker."""
  if os.path.exists(address): os.unlink(address)
  lock = GPU_LOCK
  listener = Listener(address, family="AF_UNIX", authkey=AUTH)
  if ready_msg: print(ready_msg, flush=True)

  def handle(conn):
    with conn:
      while True:
        try: name, args, kwargs = conn.recv()
        except (EOFError, OSError): return
        try:
          with lock: out = methods[name](*args, **kwargs)
          if inspect.isgenerator(out):
            # the lock is held per item, never while sending: a stream (TTS) must not block other calls (VAD) for
            # its whole length, and a full socket buffer must not block while holding the lock (a deadlock with a
            # client whose reader waits on something that needs this service)
            while True:
              with lock:
                try: item = next(out)
                except StopIteration: break
              conn.send(("item", item))
            conn.send(("end", None))
          else: conn.send(("ok", out))
        except Exception as e:  # report to the caller, keep serving
          log.exception(f"{name} failed")
          try: conn.send(("err", f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))
          except OSError: return

  while True:
    conn = listener.accept()
    threading.Thread(target=handle, args=(conn,), daemon=True).start()


class Client:
  """Thread-safe client: one connection per calling thread (calls from different threads don't interleave)."""
  def __init__(self, address: str, connect_timeout: float | None = None):
    self.address, self._local = address, threading.local()
    t0 = time.monotonic()
    while True:  # the service may still be warming up (first run on a machine: up to tens of minutes of kernel search;
                 # the launcher watches for crashed services, so wait without a deadline by default)
      try:
        self._conn(); break
      except (FileNotFoundError, ConnectionRefusedError):  # no socket yet, or a stale one from an earlier run
        if connect_timeout is not None and time.monotonic() - t0 > connect_timeout: raise TimeoutError(f"no service at {address}")
        self._local.conn = None
        time.sleep(0.5)

  def _conn(self):
    if getattr(self._local, "conn", None) is None: self._local.conn = _Client(self.address, family="AF_UNIX", authkey=AUTH)
    return self._local.conn

  def call(self, name: str, *args, **kwargs):
    c = self._conn(); c.send((name, args, kwargs))
    kind, val = c.recv()
    if kind == "err": raise RemoteError(f"{self.address} {name}: {val}")
    return val

  def stream(self, name: str, *args, **kwargs):
    c = self._conn(); c.send((name, args, kwargs))
    while True:
      kind, val = c.recv()
      if kind == "item": yield val
      elif kind == "end": return
      elif kind == "err": raise RemoteError(f"{self.address} {name}: {val}")
      else: raise RemoteError(f"unexpected reply {kind!r}")
