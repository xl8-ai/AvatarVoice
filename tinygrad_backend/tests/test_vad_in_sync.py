"""TinyVADWorker.run is a copy of AvatarVoice's VADWorker.run with the two model calls swapped for RPCs. Fail if
the copy drifts: after undoing those known swaps, the two must be identical. If you change VADWorker.run, make the
same change in tinygrad_backend/vad.py.

  python tinygrad_backend/tests/test_vad_in_sync.py   # in AvatarVoice's own venv
"""
import inspect
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from voicechat.vad import VADWorker  # noqa: E402
from tinygrad_backend.vad import TinyVADWorker  # noqa: E402

# (AvatarVoice's line, the tinygrad backend's line(s)), stripped of indentation
SWAPS = [
  (["import torch  # silero expects torch tensor"], []),
  (["prob = float(self._silero(torch.from_numpy(chunk), sr).item())"],
   ["# off the event loop: a busy speech service must never stall the asyncio loop (see rpc.py)",
    'prob = float(await asyncio.get_running_loop().run_in_executor(self._pool, self._svc.call, "vad", chunk))']),
  (["or self._smart_turn_check(self._read_ts))"],
   ["or await asyncio.get_running_loop().run_in_executor(self._pool, self._smart_turn_check, self._read_ts))"]),
]


def lines(fn):
  return [ln.strip() for ln in inspect.getsource(fn).splitlines() if ln.strip()]


def main():
  base, tiny = lines(VADWorker.run), lines(TinyVADWorker.run)
  for old, new in SWAPS:
    i = next((k for k in range(len(base)) if base[k:k + len(old)] == old), None)
    assert i is not None, f"AvatarVoice's VADWorker.run no longer contains {old}: update tinygrad_backend/vad.py"
    base[i:i + len(old)] = new
  if base != tiny:
    import difflib
    print("\n".join(difflib.unified_diff(base, tiny, "voicechat VADWorker.run (with the swaps)", "TinyVADWorker.run", lineterm="")))
    print("FAIL: tinygrad_backend/vad.py's run() has drifted from voicechat/vad.py")
    sys.exit(1)
  print("PASS: TinyVADWorker.run matches VADWorker.run apart from the model calls")


if __name__ == "__main__":
  main()
