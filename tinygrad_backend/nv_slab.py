"""Workaround for the RTX 5090 eGPU on macOS (tinygrad 33cd373a, TinyGPU driver): pool small system-memory buffers.

With the dock's small BAR window, every CPU-visible GPU buffer (a captured graph's kernel arguments, queue pages,
signals) is system memory mapped through the TinyGPU driver, and the driver allows a process only ~128 such mappings
(measured: 129 at the failure, whatever their sizes). A few big graphs use them up, so one process could hold only
~6 captured graphs, and only one process can open the eGPU at a time (the driver's lock file). AvatarVoice needs ~20
graphs on the 5090. So after the device is up, small CPU-visible allocations are carved out of a few large slabs:
one driver mapping per slab instead of one per buffer.

Slab children are never returned (graphs and signals live for the whole process), so free() ignores them.
"""
from __future__ import annotations

import os

SLAB_BYTES = int(os.environ.get("AF_TINYGRAD_NV_SLAB_MB", "64")) << 20
MAX_CHILD = 4 << 20       # bigger buffers keep their own mapping
STAGING = int(os.environ.get("AF_TINYGRAD_NV_STAGING", "8"))   # host copy staging buffers (tinygrad's default: 32 x 2 MB)


def install():
  """Patch the PCI iface's alloc/free; call after the device is opened (Device[Device.DEFAULT])."""
  import tinygrad.runtime.support.system as S
  from tinygrad.helpers import round_up
  cls = S.PCIIfaceBase
  if getattr(cls, "_avatarvoice_slab", False): return
  orig_alloc, orig_free = cls.alloc, cls.free

  def alloc(self, size, host=False, uncached=False, cpu_access=False, contiguous=False, force_devmem=False, zero=False, **kw):
    use_sys = host or ((cpu_access if self.is_bar_small() else (uncached and cpu_access)) and not force_devmem)
    if not use_sys or contiguous or size > MAX_CHILD:
      return orig_alloc(self, size, host=host, uncached=uncached, cpu_access=cpu_access, contiguous=contiguous,
                        force_devmem=force_devmem, zero=zero, **kw)
    size = round_up(size, 0x1000)
    slab, off = getattr(self, "_slab", None), getattr(self, "_slab_off", 0)
    if slab is None or off + size > slab.size:
      slab, off = orig_alloc(self, SLAB_BYTES, host=True), 0
      self._slab = slab
    self._slab_off = off + size
    buf = slab.offset(off, size)
    buf._avatarvoice_slab_child = True
    if zero: buf.cpu_view().view(fmt="B")[:] = bytes(size)
    return buf

  def free(self, b):
    if getattr(b, "_avatarvoice_slab_child", False): return
    return orig_free(self, b)

  cls.alloc, cls.free, cls._avatarvoice_slab = alloc, free, True


def shrink_staging():
  """Fewer host staging buffers for copies (each is a driver mapping). Call before the device is opened."""
  import functools
  import tinygrad.runtime.support.hcq as H
  init = H.HCQAllocatorBase.__init__
  if getattr(H.HCQAllocatorBase, "_avatarvoice_staging", False): return

  @functools.wraps(init)
  def patched(self, dev, batch_size=(2 << 20), batch_cnt=32, copy_bufs=None, **kw):
    return init(self, dev, batch_size, min(batch_cnt, STAGING), copy_bufs, **kw)
  H.HCQAllocatorBase.__init__, H.HCQAllocatorBase._avatarvoice_staging = patched, True
