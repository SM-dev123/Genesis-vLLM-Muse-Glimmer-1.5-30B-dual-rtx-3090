# SPDX-License-Identifier: Apache-2.0
"""Snapshot lifecycle for the Genesis Glimmer engine (vLLM 0.29.0), from Genesis's snapshot_ops.

CUDA checkpointing keeps the mapped weights and compiled kernels. What cannot be checkpointed (or must
not be, to keep the payload small) is released before the capture and rebuilt after the restore, the
same way Genesis did on this vLLM:

  prepare   empty engine only; record allocation and tensor identities (target and draft); drop the
            CUDA graphs; retire the PN152 direct-P2P buffers collectively; destroy the NCCL
            communicators (their Python objects stay for compiled closures); discard the KV pool.
  activate  new graph pool; NCCL rebuilt in place; PN152 rebuilt; KV pool woken at its addresses and
            zeroed; graphs recaptured with the same coverage and no recompilation.

With the RAM KV tier (OffloadingConnector, PN94 per-rank pinning, PN174 unlinked arena), prepare also
unregisters every pinned slot and punches the arena empty, so CRIU keeps a sparse file; activate
prefaults each rank's slots (in a thread, overlapped with graph capture) and registers them again.
The prefix cache and the tier's index are reset by checkpoint_api.py before prepare.

Installed with --worker-extension-cls vllm._genesis.glimmer.snapshot.GlimmerSnapshotWorker; called by
checkpoint_api.py through collective_rpc. Errors come back as rows, so a failed activation keeps
admission closed instead of killing the engine.
"""
from __future__ import annotations

import gc
import os
import time


def _tensor_identity(model):
    return {name: (id(t), t.data_ptr(), tuple(t.shape), tuple(t.stride()), str(t.dtype), t.storage_offset())
            for name, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_cuda}


def _communicators():
    from vllm.distributed import parallel_state
    seen, out = set(), []
    for name in ("_WORLD", "_TP", "_PP", "_DP", "_EP", "_DCP", "_PCP", "_ETP"):
        group = getattr(parallel_state, name, None)
        comm = getattr(group, "device_communicator", None)
        if comm is None or id(comm) in seen:
            continue
        seen.add(id(comm))
        out.append((name, group, comm))
    return out


def _graph_managers(runner):
    out = [runner.cudagraph_manager]
    spec = runner.speculator
    if spec is not None:
        for name in ("query_cudagraph_manager", "prefill_cudagraph_manager", "decode_cudagraph_manager",
                     "cudagraph_manager"):
            m = getattr(spec, name, None)
            if m is not None:
                out.append(m)
    return out


def _allocator_rows(allocator, kv_asleep):
    rows = []
    for ptr, data in sorted(allocator.pointer_to_data.items()):
        device, size, address, _ = data.handle
        if ptr != address or size <= 0 or data.tag not in ("weights", "kv_cache"):
            raise RuntimeError("unexpected cuMem allocation")
        if data.is_asleep != (data.tag == "kv_cache" and kv_asleep) or data.cpu_backup_tensor is not None:
            raise RuntimeError("unexpected cuMem backing state")
        rows.append((data.tag, device, size, address))
    if {r[0] for r in rows} != {"weights", "kv_cache"}:
        raise RuntimeError("weights and KV must live in the cuMem pools (--enable-cumem-allocator)")
    return rows


def _validate(worker, allocator, kv_asleep):
    if _allocator_rows(allocator, kv_asleep) != worker._glimmer_rows:
        raise RuntimeError("cuMem allocation identities changed")
    models = (worker.model_runner.get_model(), worker.get_draft_model())
    if [_tensor_identity(m) for m in models] != worker._glimmer_identities:
        raise RuntimeError("model tensor identities changed")


def _retire_p2p():
    """Genesis retire_direct_p2p: close the imported PN152 handle on both ranks, then free the owners."""
    import ctypes
    import torch
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_tp_group
    from vllm._genesis import ar_p2p
    state = ar_p2p._estado
    if not state.get("listo"):
        return False
    rt = ar_p2p._rt()
    rt.cudaIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
    rt.cudaIpcCloseMemHandle.restype = ctypes.c_int
    rt.cudaFree.argtypes = [ctypes.c_void_p]
    rt.cudaFree.restype = ctypes.c_int
    torch.cuda.synchronize()
    group = get_tp_group().cpu_group
    dist.barrier(group=group)
    if rt.cudaIpcCloseMemHandle(ctypes.c_void_p(state["rx_peer"])):
        raise RuntimeError("could not close the PN152 peer import")
    dist.barrier(group=group)
    for name in ("rx_local", "mio", "ctl"):
        if rt.cudaFree(ctypes.c_void_p(state[name])):
            raise RuntimeError("could not free the PN152 buffers")
    state.clear()
    state.update(listo=False, fallo=None)
    dist.barrier(group=group)
    return True


def _inventory(worker):
    from collections import Counter
    from vllm.device_allocator.cumem import CuMemAllocator
    from vllm._genesis import ar_p2p
    tags = Counter()
    for data in CuMemAllocator.get_instance().pointer_to_data.values():
        tags[data.tag] += data.handle[1]
    comms = [dict(group=name, nccl=getattr(c, "pynccl_comm", None) is not None,
                  custom_ar=getattr(c, "ca_comm", None) is not None and not getattr(c.ca_comm, "disabled", True),
                  fi_ar=getattr(c, "fi_ar_comm", None) is not None and not c.fi_ar_comm.disabled,
                  all2all=getattr(c, "all2all_manager", None) is not None)
             for name, _g, c in _communicators()]
    return dict(rank=worker.rank, allocation_bytes=dict(tags), communicators=comms,
                graphs=[len(m.graphs) for m in _graph_managers(worker.model_runner)],
                p2p_ready=bool(ar_p2p._estado.get("listo")), prepared=getattr(worker, "_glimmer_prepared", False))


# ───────────────────────── RAM KV tier (Genesis cpu_arena / release / prefault) ─────────────────────────

def _arena(worker):
    """(region, slots) of this rank's pinned RAM tier, or None without the tier."""
    try:
        from vllm.distributed.kv_transfer.kv_transfer_state import get_kv_transfer_group
        group = get_kv_transfer_group()
    except Exception:  # noqa: BLE001
        return None
    if group is None:
        return None
    from vllm.v1.kv_offload.cpu.gpu_worker import CPUOffloadingWorker, pin_mmap_region
    from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
    connector = group.connector_worker
    cpu_worker = connector.worker
    if not isinstance(cpu_worker, CPUOffloadingWorker):
        raise RuntimeError("unexpected offloading worker")
    if connector._load_jobs or connector._unsubmitted_store_jobs:
        raise RuntimeError("RAM tier still has connector transfers")
    for handler in (cpu_worker._store_handler, cpu_worker._load_handler):
        if handler._transfers or handler._transfer_events:
            raise RuntimeError("RAM tier still has transfers")
    region = cpu_worker._mmap_region
    if not isinstance(region, SharedOffloadRegion) or region.rank != worker.rank or worker.rank not in (0, 1):
        raise RuntimeError("unexpected RAM tier region")
    if "_g94_slots" not in pin_mmap_region.__code__.co_varnames:
        raise RuntimeError("PN94 per-rank host registration is not installed")
    page = region.page_size
    cpu_page = region._worker_area_end // (region.rank + 1)
    if cpu_page <= 0 or cpu_page % page or region._row_stride != 2 * cpu_page or region._base.data_ptr() % page:
        raise RuntimeError("RAM tier slots are not disjoint aligned TP2 slots")
    slots = [(region._base.data_ptr() + region.rank * cpu_page + b * region._row_stride, cpu_page)
             for b in range(region.num_blocks)]
    return region, slots


def _release_arena(worker):
    import ctypes
    import torch
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_tp_group
    found = _arena(worker)
    if found is None:
        return None
    region, slots = found
    if not region.is_pinned:
        raise RuntimeError("RAM tier was not pinned")
    group = get_tp_group().cpu_group
    torch.cuda.synchronize()
    dist.barrier(group=group)
    rt = torch.cuda.cudart()
    for address, _size in slots:
        if rt.cudaHostUnregister(address).value:
            raise RuntimeError("could not unregister a RAM tier slot")
    region.is_pinned = False
    dist.barrier(group=group)      # every registration is gone before the shared inode loses pages
    if worker.rank == 0:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.fallocate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_longlong, ctypes.c_longlong]
        libc.fallocate.restype = ctypes.c_int
        if libc.fallocate(region.fd, 3, 0, region.total_size_bytes):   # KEEP_SIZE | PUNCH_HOLE
            raise OSError(ctypes.get_errno(), "could not release the RAM tier pages")
    dist.barrier(group=group)
    worker._glimmer_arena_slots = slots
    return region.total_size_bytes


class _Prefault:
    """MADV_POPULATE_WRITE over this rank's slots in a thread (libc releases the GIL)."""

    def __init__(self, slots):
        import ctypes
        import threading
        self.slots, self.error, self.seconds = slots, None, None
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.libc.madvise.restype = ctypes.c_int
        self.thread = threading.Thread(target=self._run, name="GlimmerArenaPrefault", daemon=True)
        self.thread.start()

    def _run(self):
        import ctypes
        begin = time.monotonic()
        try:
            for address, size in self.slots:
                if self.libc.madvise(ctypes.c_void_p(address), ctypes.c_size_t(size), 23):
                    raise OSError(ctypes.get_errno(), "could not populate the RAM tier")
        except BaseException as exc:  # noqa: BLE001
            self.error = exc
        finally:
            self.seconds = time.monotonic() - begin

    def join(self):
        self.thread.join(timeout=60)
        if self.thread.is_alive():
            raise RuntimeError("RAM tier prefault deadline exceeded")
        if self.error is not None:
            raise self.error


def _register_arena(worker, prefault):
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.v1.kv_offload.cpu.gpu_worker import pin_mmap_region
    prefault.join()
    group = get_tp_group().cpu_group
    dist.barrier(group=group)
    region, slots = _arena(worker)
    if slots != worker._glimmer_arena_slots or region.is_pinned:
        raise RuntimeError("RAM tier changed while checkpointed")
    pin_mmap_region(region)
    if not region.is_pinned:
        raise RuntimeError("RAM tier registration failed")
    dist.barrier(group=group)
    return round(prefault.seconds, 3)


def prepare(worker):
    import torch
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
    from vllm.compilation.cuda_graph import CUDAGraphWrapper
    from vllm.device_allocator.cumem import CuMemAllocator
    if getattr(worker, "_glimmer_prepared", False):
        raise RuntimeError("already prepared")
    if worker.model_runner.req_states.req_id_to_index:
        raise RuntimeError("requests are still active")
    required = {"NCCL_P2P_DISABLE": "0", "NCCL_CUMEM_ENABLE": "0", "GENESIS_ENABLE_PN152_AR_P2P": "1"}
    if any(os.environ.get(k) != v for k, v in required.items()):
        raise RuntimeError("the snapshot needs the production transport settings")
    inv = _inventory(worker)
    if any(c["custom_ar"] or c["fi_ar"] or c["all2all"] for c in inv["communicators"]):
        raise RuntimeError("unvalidated communicator state")
    if not inv["p2p_ready"]:
        raise RuntimeError("PN152 is not initialized; refusing a degraded capture")
    torch.cuda.synchronize()
    allocator = CuMemAllocator.get_instance()
    worker._glimmer_rows = _allocator_rows(allocator, kv_asleep=False)
    models = (worker.model_runner.get_model(), worker.get_draft_model())
    worker._glimmer_identities = [_tensor_identity(m) for m in models]
    worker._glimmer_manager_keys = [set(m.graphs) for m in _graph_managers(worker.model_runner)]
    for m in _graph_managers(worker.model_runner):
        m.graphs.clear()
        m._graphs_captured = False
    CUDAGraphWrapper.clear_all_graphs()
    BreakableCUDAGraphWrapper.clear_all_graphs()
    gc.collect()
    torch.cuda.synchronize()
    worker._glimmer_p2p = _retire_p2p()
    worker._glimmer_comms = []
    for name, _group, comm in _communicators():
        nccl = getattr(comm, "pynccl_comm", None)
        if nccl is None:
            continue
        if not nccl.available or nccl.disabled:
            raise RuntimeError("inactive NCCL communicator")
        worker._glimmer_comms.append((comm, nccl, nccl.group, nccl.device))
        nccl.destroy()
        comm.pynccl_comm = None
    arena_bytes = _release_arena(worker)
    allocator.discard("kv_cache")
    _validate(worker, allocator, kv_asleep=True)
    gc.collect()
    torch.cuda.empty_cache()
    worker._glimmer_prepared = True
    return dict(inv, prepared=True, kv_in_snapshot=0, ram_tier_bytes=arena_bytes, ram_tier_in_snapshot=0)


def activate(worker):
    import ctypes
    import torch
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
    from vllm.compilation.counter import compilation_counter
    from vllm.compilation.cuda_graph import CUDAGraphWrapper
    from vllm.device_allocator.cumem import CuMemAllocator
    from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    from vllm.platforms import current_platform
    if not getattr(worker, "_glimmer_prepared", False):
        raise RuntimeError("activation requires a prepared engine")
    begin = time.monotonic()
    compiled = vars(compilation_counter).copy()
    allocator = CuMemAllocator.get_instance()
    _validate(worker, allocator, kv_asleep=True)
    # The last graph retired its pool ID: one fresh shared pool for every wrapper and manager.
    pool = current_platform.graph_pool_handle()
    type(current_platform)._global_graph_pool = pool
    for w in list(CUDAGraphWrapper._all_instances) + list(BreakableCUDAGraphWrapper._all_instances):
        w.graph_pool = pool
    for m in _graph_managers(worker.model_runner):
        m.pool = pool
    gc.collect()
    torch.cuda.empty_cache()
    for comm, nccl, group, device in worker._glimmer_comms:
        if comm.pynccl_comm is not None:
            comm.pynccl_comm.destroy()
        PyNcclCommunicator.__init__(nccl, group, device=device)
        comm.pynccl_comm = nccl
    if worker._glimmer_p2p:
        from vllm._genesis import ar_p2p
        if not ar_p2p.asegurar_inicializado():
            raise RuntimeError("PN152 reconstruction failed")
    comm_ready = time.monotonic()
    worker.wake_up(tags=["kv_cache"])
    _validate(worker, allocator, kv_asleep=False)
    rt = CudaRTLibrary()
    memset = rt.lib.cudaMemset
    memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    memset.restype = ctypes.c_int
    for data in allocator.pointer_to_data.values():
        if data.tag == "kv_cache":
            rt.CUDART_CHECK(memset(data.handle[2], 0, data.handle[1]))
    torch.cuda.synchronize()
    kv_ready = time.monotonic()
    slots = getattr(worker, "_glimmer_arena_slots", None)
    prefault = _Prefault(slots) if slots else None
    try:
        graph_bytes = worker.model_runner.capture_model()
        torch.cuda.synchronize()
    finally:
        if prefault is not None:
            prefault.thread.join(timeout=60)
    graphs_ready = time.monotonic()
    prefault_s = _register_arena(worker, prefault) if prefault is not None else None
    arena_ready = time.monotonic()
    _validate(worker, allocator, kv_asleep=False)
    if [set(m.graphs) for m in _graph_managers(worker.model_runner)] != worker._glimmer_manager_keys:
        raise RuntimeError("graph recapture changed the graph coverage")
    delta = {k: v - compiled[k] for k, v in vars(compilation_counter).items()}
    if any(delta[k] for k in ("num_backend_compilations", "num_inductor_compiles", "num_aot_compiles")):
        raise RuntimeError("activation recompiled model code")
    worker._glimmer_prepared = False
    return dict(rank=worker.rank, communication_s=round(comm_ready - begin, 3), kv_s=round(kv_ready - comm_ready, 3),
                graphs_s=round(graphs_ready - kv_ready, 3), ram_tier_prefault_s=prefault_s,
                ram_tier_register_s=round(arena_ready - graphs_ready, 3), total_s=round(time.monotonic() - begin, 3),
                graph_bytes=graph_bytes)


def _row(name, worker, fn):
    try:
        return fn(worker)
    except Exception as exc:  # noqa: BLE001
        import traceback
        frames = traceback.extract_tb(exc.__traceback__)[-8:]
        return {"snapshot_error": type(exc).__name__, "message": str(exc)[:800], "rank": worker.rank,
                "operation": name, "frames": [f"{f.filename}:{f.lineno} {f.name}" for f in frames]}


class GlimmerSnapshotWorker:
    def glimmer_snapshot_inventory(self):
        return _row("inventory", self, _inventory)

    def glimmer_snapshot_prepare(self):
        return _row("prepare", self, prepare)

    def glimmer_snapshot_activate(self):
        return _row("activate", self, activate)
