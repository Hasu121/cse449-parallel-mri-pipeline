---
name: parallel-architecture
description: Engineering standards for native Windows Python spawn multiprocessing, zero thread oversubscription, i7-13700H P-core affinity, L2 SharedMemory ring buffers, C++/OpenMP scheduling, and Windows WDDM L4 concurrency.
---

# Parallel Architecture Standards (Windows Hybrid CPU + RTX 4060)

## 1. Native Windows `spawn` Safety
- Every multiprocessing entrypoint MUST guard execution under `if __name__ == "__main__":` and explicitly use `mp.get_context("spawn")`.
- Worker targets and dataset transforms MUST be top-level picklable functions/classes (no lambdas, nested closures, or unpicklable open handles).
- Pass lightweight descriptors (file paths, indices, `shm.name`, shape/dtype) to workers; initialize heavy state inside worker `initializer` hooks.

## 2. Zero Thread Oversubscription
Inside **every** Python worker process/thread (and worker `init_fn`), enforce single-threaded native backends before work begins:
- `cv2.setNumThreads(1)` and `cv2.ocl.setUseOpenCL(False)`
- `torch.set_num_threads(1)`
- Environment vars before imports: `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`
Never allow N workers to each spawn 14–20 internal threads.

## 3. Hybrid i7-13700H P-Core Affinity Helper
Verified Windows topology via `GetSystemCpuSetInformation`:
- **P-cores (6 physical / 12 logical):** CPUs `[0..11]` — primary physical slots `[0, 2, 4, 6, 8, 10]`, HT siblings `[1, 3, 5, 7, 9, 11]`.
- **E-cores (8 physical / 8 logical):** CPUs `[12..19]`.
- Pin via `psutil.Process().cpu_affinity(cpus)` (Python) or Win32 `SetProcessAffinityMask` (C++). Benchmark **P-core pinned** (preferring physical slots `[0,2,4,6,8,10]` for `N<=6`, then `[0..11]` for `N<=12`) against **unpinned** runs to quantify hybrid core skew.

## 4. Custom L2 `SharedMemory` Ring Buffer Rules
- Pre-allocate `K` fixed-size slots in parent (`SharedMemory(create=True, size=...)`); pass **only `shm.name`**, slot shape, and dtype to workers (never pickle `SharedMemory` objects on Windows).
- **Windows Lifetime Rule:** Windows destroys page-file-backed `SharedMemory` the moment all open handles close (`unlink()` is a no-op). Parent MUST keep its handle open until all workers finish attaching/processing.
- **Flow Control:** Use two bounded queues (`free_q` initialized with slot IDs `0..K-1`, `ready_q` for filled slots). Every `get()`/`put()` MUST use an explicit timeout (`timeout=10.0`) to detect deadlocks.
- **Clean Shutdown & Zero Leaks:** Push one `None` sentinel per worker; join all workers with timeout; workers MUST call `shm.close()` inside `finally`; parent calls `shm.close()` and `shm.unlink()` in `finally`. Verify zero leaked handles/blocks after every test.

## 5. C++ / OpenMP & L4 Windows WDDM Rules
- **GCC 13.1.0 OpenMP:** Compile with `g++ -O3 -fopenmp -march=native` (note: MinGW has no C++ OpenCV headers; use self-contained C++ / header-only `stb_image.h`). Sweep `schedule(static)`, `schedule(dynamic, chunk)`, and `schedule(guided)` across thread counts and P-core vs. unpinned affinity to expose static-barrier stragglers on E-cores.
- **L4 Concurrency on WDDM:** CUDA MPS is Linux-only. On Windows WDDM, benchmark multi-process workers (isolated CUDA contexts, higher VRAM/time-slicing) alongside single-process multi-stream threads (`torch.cuda.Stream` + `ThreadPoolExecutor`) to isolate driver overhead.
