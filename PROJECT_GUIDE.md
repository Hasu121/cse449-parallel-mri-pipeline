# Understanding This Project

A study guide for both group members. Read it with the code open. By the end you should be able to explain every result without notes.

## 1. The idea in one minute

A GPU can only classify images as fast as the CPU prepares them. The pipeline is like a kitchen: cooks (CPU workers) prepare plates and one waiter (the GPU) serves them.

- If one cook already keeps the waiter busy, more cooks do nothing.
- If each plate takes long to prepare, you need more cooks.
- Every cook needs time to arrive (start-up) and space to stand (memory).

**Question:** how many workers should we use, and can we predict it? **Answer:** it depends on how heavy the CPU work is, how many images there are, and how much memory each worker takes.

## 2. The workflow

```
JPEG file -> decode -> crop -> resize -> normalise -> batch -> copy to GPU -> model -> result
|------------------ CPU: L1 ------------------|  |-- L2 --|  |-------- GPU: L3, L4 --------|
```

| Level | Idea | Read this code |
| :--- | :--- | :--- |
| L1 | Split images over CPU cores | `run_threads_ram`, `run_processes_ram` in `src/preprocess.py`; `cpp/preprocess_omp.cpp` |
| L2 | CPU prepares the next batch while the GPU runs this one | the three `run_*_l2` functions in `src/pipeline.py`; `src/shm_worker.py` |
| L3 | Use one GPU better | `src/gpu_bench.py` |
| L4 | Several models on one GPU | `run_l4a_*` (processes) and `run_l4b_*` (threads) in `src/gpu_bench.py` |
| Tuner | Predict the worker count | `predict_throughput`, `plan_workers` in `src/autotuner.py` |

## 3. Five ideas to know well

**Threads and processes.** Threads share one Python program, so they start instantly but compete for its lock (the GIL). Processes are separate programs: slower to start, more memory, no shared lock. Our threads win up to 6 workers and processes win at 12 and above.

**The slowest stage sets the speed.** With workers running in parallel:

> speed = min(CPU rate with N workers, GPU rate)

Without workers the times add up: 1 / speed = 1 / CPU rate + 1 / GPU rate. *Try it:* the CPU does 1,000 images/s and the GPU 1,000. With no workers you get 500. With one worker you get up to 1,000.

**Our ring buffer.** A fixed block of shared memory is cut into slots. A worker takes a free slot, fills it with a batch and announces it. The main program copies the batch out and frees the slot. If no slot is free the workers wait, which is called back-pressure. The workers never import PyTorch, so each one is small and starts quickly. That is why 20 of them fit.

**FP16.** Numbers use 16 bits instead of 32, so the GPU's tensor cores can be used and less data moves. We got 2.5 to 2.6 times the speed at batch 32, and 2.25 to 2.9 times at batch 64. Part of this is clock speed, because the GPU ran 5 to 18% slower in FP32.

**Fair testing.** Discard the warm-up, wait for the GPU before reading the clock, repeat, randomise the order, and compare with the best simple alternative. Several of our first results were wrong because one of these was missing.

## 4. Metrics, with worked examples

| Metric | Formula | Example from our data |
| :--- | :--- | :--- |
| Speedup | rate with N / rate with 1 | C++: 5,552 / 699 = 7.9 |
| Efficiency | speedup / N | 7.9 / 20 = 40% |
| Karp–Flatt | (1/S − 1/N) / (1 − 1/N) | (1/7.95 − 0.05) / 0.95 = 0.080, so about 8% acts as serial |
| ET_slope | slope of efficiency per doubling of workers | processes −14.1, threads −21.8 (up to 8 workers) |
| RUE (compute) | achieved FLOP/s / peak FLOP/s | ResNet-50, FP16: 925 × 8.17 billion = 7.6 of 63.4 TFLOPS, so 12% |
| RUE (memory) | peak memory used / total memory | U-Net, 3 processes: 97% |
| PPSE | speedup / increase in power | ResNet-50, two T4 GPUs, strong scaling: 1.71 / 1.98 = 0.86 |
| MBEPR | increase in bandwidth per GPU / increase in total power | about 0.5 for any two equally busy GPUs |
| p99 latency | 99% of batches finish within this time | U-Net, 3 processes: 3.2 s |

**Notes on Bahbouh and Ahmad (2025), which you may be asked about.**

- *ET_slope:* the text says "linear regression on (scale level, efficiency)". The example in Figure 3b (slope −11.94) works only if levels are counted 1st, 2nd, 3rd, that is, per doubling. We checked this and a test reproduces their number.
- *Table 2 has an apparent error:* it gives a 4-GPU speedup of 3.60×, but Table 1 gives 94.74 / 24.93 = 3.80×. Their 95% efficiency matches 3.80.
- *RUE_memory:* the paper says higher is better. Our U-Net result shows the limit of that: at 97% memory, throughput fell by almost a third.

## 5. See it yourself

Run these and predict the outcome **before** you look.

```powershell
python -m pytest bench -q             # all checks, about 25 seconds
python bench/stage9_metrics.py        # recomputes RUE and ET_slope from the CSV files
```

Small experiments:

1. Open `results/stage2_pipeline.csv` in Excel. Filter ResNet-50, batch 32. Where does GPU idle time drop, and why does it stop dropping?
2. In `results/stage8_tuner_sweep.csv`, compare U-Net and ResNet-50 with light denoising. Why does U-Net stop improving at 2 workers? *(Its GPU rate is only about 185 images/s.)*
3. Work out by hand when one worker beats none for ResNet-50, using start-up 3.4 s and rates of 517 and 881 images/s. *(3.4 / (1/517 − 1/881) is about 4,250 images.)*

## 6. Check yourself

Answer aloud, then open the answer.

<details><summary>1. Why is one worker enough for the original workload?</summary>
One worker prepares about 1,500 images/s and ResNet-50 on this GPU handles about 900. The GPU is the slowest stage, so more workers cannot help.</details>

<details><summary>2. Why does DataLoader fail at 12 workers with denoising when the ring runs at 20?</summary>
Each DataLoader worker loads PyTorch and CUDA and reserves about 1 GB. Windows limits total reserved memory. On light preprocessing, 24 of 27 DataLoader runs at 12 workers succeeded (failing only on U-Net at batch 32), but with denoising every 12-worker run failed. One of the two denoising experiments logged `WinError 1455`, the Windows out-of-memory error; the other recorded only "no progress for 300 s", so memory is the likely cause there. In one experiment 8 workers failed too, probably because less memory was free. Our ring workers load neither PyTorch nor CUDA.</details>

<details><summary>3. Why can stream overlap give only about 5%?</summary>
It hides the copy, and the copy is 1.6 ms of a 35 ms batch.</details>

<details><summary>4. Why is C++ self-speedup of 7.9× misleading?</summary>
Its one-thread version is slower than Python with OpenCV (699 against 1,724). Against the best serial version it is 3.2×.</details>

<details><summary>5. Why did the first ViT and ResNet robustness comparison need repeating?</summary>
Each model was scored on different images. A fair comparison uses the same images, unseen by both.</details>

<details><summary>6. Why is 99% accuracy not proof that this works in a hospital?</summary>
Two thirds of the test images closely resemble a training image, and there is no data from another source.</details>

<details><summary>7. What does the tuner still get wrong?</summary>
Its memory limit is slightly too strict: it allowed 5 workers when 6 ran, which cost up to 21%. It also treats the stages as independent.</details>
