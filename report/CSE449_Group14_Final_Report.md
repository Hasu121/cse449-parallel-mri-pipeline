# Four Levels of Parallelism in a Brain Tumor MRI Pipeline on One Windows Workstation

**Course:** CSE 449, Parallel and Distributed Computing
**Group 14:** Hasnain Ashraf (`24241162`), Shahed Parvez Kallol (`23101263`)
**Date:** December 2026
**Data for every number:** [MASTER_TRACEABILITY_TABLES.md](MASTER_TRACEABILITY_TABLES.md); Section 9 uses [its own data file](../results/external_t4x2/ddp_scaling_power.csv)

---

## Abstract

Adding workers to a deep learning pipeline helps only while the stage being parallelised is the slowest one. We measure this at four levels on one Windows laptop (Intel i7-13700H, RTX 4060 8 GB), using brain tumor MRI classification as the workload: CPU data parallelism, pipeline parallelism, GPU parallelism, and several models sharing one GPU.

**CPU:** preprocessing reaches 7,730 images/s with 20 processes. Python threads lose 38% of their speed between 6 and 12 workers, and most of it returns when they are kept on performance cores. **Pipeline:** one worker is enough to feed the GPU when preprocessing is light. When it is heavy, ResNet-50 needs 8 or more. PyTorch's `DataLoader` runs out of memory at 12 workers on this machine because every worker loads CUDA; our shared-memory ring buffer runs with 20 and, on the heaviest workload, is 47% faster than the best `DataLoader` setting that ran. **GPU:** FP16 gives 2.5 to 2.9 times the speed of FP32 with matching predictions on at least 1,091 of 1,092 test images. **Prediction:** a simple model of stage speeds picked a worker count within 1.4% of the best in the four of six heavy cases where its choice could run. With a memory limit added, its choice ran in every case of a new workload, at a cost of up to 21% of the speed.

For the models themselves, ViT-B/16 is much more robust to noise than ResNet-50 (43 points of Macro-F1 on the same unseen images) but 2.6 times slower. A cascade of the two runs 2.5 times faster than ViT-B/16 on clean images. We also list which of our first conclusions changed when we re-tested them. A separate cloud experiment (Section 9) adds a second GPU, which made training 1.71 to 1.92 times faster.

---

## 1. Introduction

A deep learning pipeline has several stages: read an image, preprocess it on the CPU, copy it to the GPU, and run the model. Adding workers helps only while the stage being parallelised is the slowest one. Common advice such as "set `num_workers=8`" ignores this.

We ask: **for a given model and workload on one workstation, which mix of CPU, pipeline and GPU parallelism is fastest, and can the right worker count be predicted from the speed of each stage?**

Brain tumor MRI classification is the workload. The subject is parallelism, which we study at four levels:

| Level | Question | What we compare |
| :--- | :--- | :--- |
| L1: CPU data parallelism | How should preprocessing be spread over cores? | Serial, threads, processes, C++/OpenMP |
| L2: Pipeline parallelism | How should CPU work overlap with GPU work? | Sequential, PyTorch `DataLoader`, our shared-memory ring |
| L3: GPU parallelism | How should one GPU be used? | Batch size, FP32/FP16, transfer overlap, GPU preprocessing |
| L4: Concurrency | Can several models share one GPU? | Separate processes, several streams in one process |

**Our contributions** are a shared-memory ring buffer whose workers do not load CUDA, an auto-tuner tested against fixed worker counts, and a set of re-tests that corrected several of our own first conclusions (Section 7).

## 2. Related Work

| Work | What it provides | How we use it |
| :--- | :--- | :--- |
| Amdahl (1967); Gustafson (1988); Karp & Flatt (1990) | Strong scaling, weak scaling, measured serial fraction | Analysis of CPU scaling |
| Mohan et al. (2021) | Data stalls in training pipelines, by storage tier | Separate disk, page-cache and RAM measurements |
| Bahbouh & Ahmad (2025) | NNoPP, a framework that scores parallel ML on seven criteria, not only speed. It defines RUE, ET_slope, PPSE and MBEPR | We compute RUE and ET_slope on the laptop (Section 4.5), PPSE and an estimate of MBEPR on two cloud GPUs (Section 9), and also report failures, start-up cost and memory |
| Micikevicius et al. (2018) | Mixed-precision training | FP16 speed and prediction agreement |
| He et al. (2016); Dosovitskiy et al. (2021); Ronneberger et al. (2015) | ResNet, ViT, U-Net | Three workloads with different GPU cost |
| Selvaraju et al. (2017); Abnar & Zuidema (2020) | Grad-CAM, Attention Rollout | Visual checks of model focus |
| Cheng et al. (2015); Nickparvar (2021) | Brain tumor MRI data | Source of the images |

## 3. Experimental Setup

**Machine.** Intel i7-13700H (6 performance cores with 12 threads, 8 efficiency cores, 20 threads in total), 32 GB RAM, NVIDIA RTX 4060 Laptop GPU with 8 GB, Windows 11, Python 3.13, PyTorch 2.9 (CUDA 13.0), OpenCV 4.12, GCC 13.1 with OpenMP.

**Measurement.** Warm-up is discarded and the GPU is synchronised before timers are read. Each configuration runs at least three times in random order and we report medians. Process start-up is timed separately from steady speed. Runs pause when the GPU passes 80 °C. Failures are stored as rows, not dropped.

**Noise.** The laptop GPU changes clock speed with temperature. The same ResNet-50 setting (batch 32, FP16) gave between 846 and 982 images/s across stages. Differences of a few percent between separate stages should not be read as real effects.

**Data.** The Kaggle archive holds 10,936 images. Removing 465 exact duplicates leaves 10,471: 5,505 for training, 1,092 for testing, and 3,874 with added blur, noise or motion. Perceptual hashing showed two problems:

- 97.5% of the corrupted images are altered copies of training images, so they measure sensitivity to artefacts, not performance on new patients.
- 66.3% of test images are close to a training image (hash distance up to 6). We therefore also report a stricter subset of 368 test images with no close match.

Images are 224 × 224 pixels and about 8 KB each, so the basic preprocessing takes only about 0.6 ms per image. This matters for every result below: it is a **light CPU workload**. Section 5 adds a heavier one.

## 4. Results by Level

### 4.1 L1: CPU data parallelism

![Threads and processes at high worker counts, and pipeline throughput with denoising](../figures/stage8_systems.svg)

| Method | 1 worker | 6 workers | 12 workers | 20 workers |
| :--- | ---: | ---: | ---: | ---: |
| Threads, any core | 1,744 | 6,332 | 3,938 | 3,689 |
| Threads, P-cores only | 1,695 | 6,441 | 5,812 | not run |
| Processes, any core | 1,178 | 4,826 | 6,609 | **7,730** |
| C++/OpenMP, full pipeline | 699 | 3,145 | 4,410 | 5,552 |

*Images/s, medians. Python values at 6 and 12 workers, and processes at 20, are from the Session 8 re-test; the others are from Stage 1.*

1. **Threads are best up to 6 workers.** OpenCV releases Python's global lock (GIL) and threads have almost no start-up cost.
2. **Threads get slower beyond 6.** Going from 6 to 12 threads loses 38% of throughput. Restricting them to P-cores recovers most of it (+48% at 12 threads).
3. **Processes keep scaling to 20 workers.** On the same 8 efficiency cores, processes reach 4,038 images/s and threads only 2,824. The hardware is identical, so the loss comes from something threads share inside one process. The GIL is the likely cause; we did not trace it directly.
4. **C++/OpenMP scales well but starts slow.** It gains 7.9× over its own single-thread speed, but that baseline is less than half of Python with OpenCV. Against the best serial version its speedup is 3.2×. Self-relative speedup alone would be misleading.
5. **OpenMP schedules do not differ measurably.** At 20 threads, static, dynamic and guided medians lie within about 3% and their ranges overlap.

### 4.2 L2: Pipeline parallelism

Overlapping CPU and GPU work cuts GPU idle time from 45% to 4% for ResNet-50 (517 to 881 images/s) and from 23% to 1% for ViT-B/16 (261 to 330 images/s). **One worker is enough** for this light workload.

![Pipeline throughput and GPU idle time](../figures/stage2_throughput_and_gpu_idle.svg)

| ResNet-50, 6 workers | Start-up | Steady speed | One pass over 5,505 images |
| :--- | ---: | ---: | ---: |
| PyTorch `DataLoader` | 19.4 s | **912/s** | 211/s |
| Our shared-memory ring | **5.0 s** | 856/s | **459/s** |

The trade-off is clear. Each `DataLoader` worker loads PyTorch and CUDA, which costs about 3.3 s per worker on Windows. Our ring's workers do not, so it starts 3.9× faster. In steady state the ring is about 6% slower, because the main thread copies each batch from shared memory into pinned memory. It is therefore not a zero-copy design.

**Short jobs do not benefit.** For a single pass over 5,505 images, plain sequential code (548/s) matches one `DataLoader` worker (534/s) and one ring worker (538/s), because start-up cancels the gain.

**Storage.** When reads bypass the Windows page cache, `DataLoader` needs two workers instead of one (743 to 894 images/s). The ring shows no such change (851 and 847). **Queue depth** from 2 to 16 slots changes throughput by only 2%.

### 4.3 L3: GPU parallelism

![Batch size and precision](../figures/stage3_l3a_batch_precision.svg)

- **FP16 is the largest single gain:** 2.5× for ResNet-50 (batch 32), 2.9× for ViT-B/16 and 2.8× for U-Net (batch 64). At batch 1, ResNet-50 is slower in FP16 (163 against 186 images/s).
- **Overlapping transfer with compute gives 4.6%** over ordinary pinned transfer, in 12 interleaved pairs (range 4.2 to 5.6%). A copy takes 1.6 ms of a 35 ms batch, so about 5% is the most it could give.
- **Normalising on the GPU raises throughput 16.6%** when the CPU step is not overlapped. Of the 6.0 ms saved per batch, 4.8 ms is CPU work avoided and only 1.2 ms is a faster copy. With a CPU worker running in parallel, most of this gain should already be hidden.

### 4.4 L4: Several models on one GPU

![Concurrency latency and memory](../figures/stage3_l4_latency_and_vram.svg)

- **Concurrency helps mainly at batch size 1,** where one stream cannot fill the GPU. Two ResNet-50 processes give 271 images/s against 191 for one. At batch 32, extra workers add latency and no throughput.
- **Neither method always wins.** Streams in one process are faster for ResNet-50 at batch 8 and use up to 912 MB less memory. Separate processes are faster for ResNet-50 at batches 1 and 32.
- **Near the memory limit, separate processes fail badly without an error.** With three U-Net processes at batch 32, throughput falls from 170 to 118 images/s and p99 latency rises from 0.65 to 3.2 s. Both methods show about 7.9 of 8.2 GB in use, so the likely cause is Windows moving GPU memory to system RAM. We infer this from the timing and did not measure paging directly.

### 4.5 Efficiency metrics from Bahbouh and Ahmad (2025)

**ET_slope** is the slope of strong-scaling efficiency as the worker count doubles, in percentage points per doubling. Closer to zero is better. We regress on the scale level (1st, 2nd, 3rd, ...), because only that reading reproduces the slope of −11.94 in the paper's own Figure 3b.

| Workload | Efficiency at 1, 2, 4, 8 workers | ET_slope |
| :--- | :--- | ---: |
| C++/OpenMP, light | 100, 92, 83, 65% | −11.6 |
| Processes, light | 100, 90, 76, 58% | −14.1 |
| Threads, light | 100, 91, 75, 33% | −21.8 |
| ResNet-50 pipeline, light denoising | 100, 93, 88, 63% | −11.5 |
| ResNet-50 pipeline, heavy denoising | 100, 92, 87, 57% | −13.4 |

Threads scale worst, as Section 4.1 suggests. The metric shares a weakness with self-relative speedup: C++ gets a good score partly because its single-worker speed is low.

**RUE** compares what is used with what the hardware offers. The paper assigns each task the smallest hardware partition that fits. A laptop GPU cannot be partitioned, so we use the whole GPU. Its peak is 15.9 TFLOPS in FP32 and 63.4 in FP16 (calculated from core count and the highest clock we logged).

| Batch 32 | RUE compute, FP32 | RUE compute, FP16 | RUE memory, FP16 |
| :--- | ---: | ---: | ---: |
| ResNet-50 | 19.1% | 11.9% | 3.7% |
| ViT-B/16 | 27.8% | 18.3% | 6.7% |
| U-Net | 31.2% | 19.7% | 23.4% |

- **FP16 is faster but uses a smaller share of its peak.** The peak is four times higher, while the speed rises only 2.5 to 2.6 times. RUE compute should not be compared across precisions as if higher were always better.
- **High memory use is not always good.** The paper treats a higher RUE as better. Three U-Net processes reach 97% of GPU memory, and throughput is 32% lower than with one.

The paper's PPSE and MBEPR compare several GPUs with one, so they cannot be computed on this laptop. Section 9 reports them for two cloud GPUs.

## 5. Predicting the Best Worker Count

The auto-tuner measures the CPU rate for each worker count and the GPU rate for each model, takes the slower stage as the predicted throughput, and picks the smallest worker count within 5% of the best prediction.

### 5.1 Light workload: one worker, for short and medium jobs

On the original workload (189 runs: 3 models, 3 batch sizes, 7 worker counts, 3 repeats) the tuner chose **one worker for all nine model and batch pairs**. That is not strong evidence for the tuner, because a fixed rule of "always use 1" gives the same answer. In steady state it lost 6.7% on average, and simply fixing 2 workers lost 4.4%. Its absolute predictions were also 35% off on average.

Start-up time changes the picture. Average extra time against the best choice:

| Policy | 1,000 images | 5,505 images | 20,000 images | 1,000,000 images |
| :--- | ---: | ---: | ---: | ---: |
| No workers | **0.0%** | 2.6% | 15.7% | 28.3% |
| 1 worker (the tuner's pick) | 63.5% | **2.5%** | **2.3%** | 7.3% |
| 2 workers | 138.6% | 15.2% | 4.8% | **4.2%** |
| 8 workers | 586.7% | 100.5% | 32.7% | 4.5% |

**The best worker count depends on job size.** One worker overtakes no workers only after about 2,600 to 6,900 images.

### 5.2 Heavy workload: a real test

We added non-local-means denoising, a standard MRI step, at two strengths (about 7 and 15 ms per image on one worker). Predictions were saved before any pipeline run.

| Denoising | Model | Tuner's pick | Best that ran | Loss at tuner's pick | Loss with 1 worker |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Light | ResNet-50 | 12 | 8 | **could not run** | 80% |
| Light | ViT-B/16 | 4 | 4 | 0.0% | 64% |
| Light | U-Net | 2 | 4 | 1.3% | 26% |
| Heavy | ResNet-50 | 12 | 8 | **could not run** | 78% |
| Heavy | ViT-B/16 | 8 | 8 | 0.0% | 78% |
| Heavy | U-Net | 4 | 6 | 1.1% | 65% |

- **Where its choice could run, the tuner was within 1.4% of the best.** Its predictions were 5.6% off on average over 30 settings.
- **It ignores memory.** It chose 12 workers for ResNet-50, but `DataLoader` never started with 12. Each worker reserves about 1 GB because it loads CUDA, and Windows limits total reserved memory. The start-up hung and was stopped after 300 s. The same failure on the Section 5.3 workload logged `WinError 1455`, the Windows out-of-memory error for reserved memory.
- **A fixed 8 workers also did well** in steady state (1.6% average loss) but took 37 s to start.
- **Our ring buffer removes the limit.** Its workers do not load CUDA. It ran with 12 to 20 workers and started in 1.3 to 2.7 s. With heavy denoising it reached 459 images/s at 20 workers, 47% above the best `DataLoader` result (313 at 8 workers). With light denoising the gain was small (755 against 709, with overlapping ranges), and at 8 workers `DataLoader` was slightly faster (709 against 668).

This is the clearest case for parallelism in the study: **when CPU work is heavy, worker count matters a great deal, and how workers are built decides how many can run.**

### 5.3 Adding memory and job size

We then gave the tuner two more inputs. It measures the memory one worker reserves (0.99 GB) and the memory Windows still has free (6.9 GB), and rules out counts that do not fit. If the number of images is known, it also adds start-up time. We tested it on a third denoising strength, again saving its choices first.

| Model | Old rule | New rule | Best that ran | Loss, new rule |
| :--- | ---: | ---: | ---: | ---: |
| ResNet-50 | 12, could not run | 4 | 6 | 16% |
| ViT-B/16 | 8, could not run | 4 | 6 | 21% |
| U-Net | 4 | 4 | 4 | 0% |

- **Every new choice ran.** This time `DataLoader` failed at 8 workers as well as 12, because less memory was free than in Section 5.2. A fixed worker count that worked one day failed on another.
- **The limit is slightly too strict.** It allowed 5 workers, but 6 ran. That cost up to 21% of steady speed.
- **Job size helps.** For 1,000 images it chose 2 workers, which was best for all three models. For 5,505 images it was within 6% of the best, while one worker took 57 to 88% longer.

This is one test on one machine, so it shows that the idea works, not how often it will.

## 6. Do the Fast Settings Keep the Model Accurate?

We fine-tuned ResNet-50 and ViT-B/16 with 5-fold cross-validation, keeping near-duplicate images in the same fold. U-Net is used only as a speed workload, because this dataset has no tumor masks.

**Precision.** FP16 and FP32 predictions agree on all 1,092 test images for ViT-B/16 and on 1,091 for ResNet-50. We see no meaningful accuracy cost on this test set.

**Accuracy.** Mean ± standard deviation of Macro-F1 over five separately trained models:

| System | Test, all 1,092 | Test, 368 with no close match | Corrupted, 3,502 unseen |
| :--- | ---: | ---: | ---: |
| ResNet-50 | 99.14 ± 0.17 | **99.15 ± 0.35** | 67.95 ± 5.42 |
| ViT-B/16 | 98.88 ± 0.35 | 97.93 ± 0.62 | **87.57 ± 2.30** |
| Cascade | **99.38 ± 0.19** | 99.00 ± 0.40 | 84.16 ± 3.87 |

**Robustness.** Each corrupted image is scored by a model that never saw its source image, and both models are scored on the same images.

![Robustness on the same unseen images, and measured cascade speed](../figures/stage8_models.svg)

| Condition | Images | ViT-B/16 minus ResNet-50 (points) | 95% interval |
| :--- | ---: | ---: | ---: |
| Clean | 5,505 | −0.7 | −1.0 to −0.3 |
| Blurred | 1,589 | +2.9 | +1.2 to +4.8 |
| Motion | 372 | +24.9 | +19.2 to +30.6 |
| Noisy | 1,541 | **+43.2** | +40.3 to +46.2 |

ViT-B/16 is far more robust to noise and motion here, while ResNet-50 is slightly better on clean images. The gap varies by fold (30 to 61 points for noise). The two models also differ in pretraining and learning rate, so we cannot say that architecture alone is the cause.

**Cascade.** ResNet-50 handles every image and passes those below 0.94 confidence to ViT-B/16. The threshold was chosen on training folds, not on the test set. Speeds were measured by running the full pipeline:

| System | Clean images/s | Corrupted images/s |
| :--- | ---: | ---: |
| ResNet-50 | 909 | 820 |
| ViT-B/16 | 350 | 353 |
| Cascade | **874** | **455** |

The cascade runs 2.5× faster than ViT-B/16 on clean images and 1.3× faster on corrupted ones, where about 40% of images are passed on. On corrupted images it recovers most of ResNet-50's loss but stays about 3 points below ViT-B/16. Its gain on the full clean test set is only a few images and disappears on the strict subset, so **the benefit is speed, not higher clean accuracy**. The corrupted images also helped choose the threshold, so that column is slightly optimistic.

![Grad-CAM and Attention Rollout examples](../figures/stage5_explainability.svg)

## 7. Re-tests and Corrections

Session 8 re-tested our main claims. These changed:

| First conclusion | After re-testing |
| :--- | :--- |
| Processes peak at 6 workers and then slow down | They scale to 20 workers (7,730 images/s) once every worker is ready before timing starts and work is sent in chunks of 64 |
| Stream overlap gives +12.7% | +4.6%. The first figure compared against slower pageable transfer |
| GPU preprocessing gains come from faster transfer | About 80% comes from avoiding CPU work |
| Streams always beat separate processes | It depends on model and batch size |
| ResNet-50 needs two workers when reading from disk | True for `DataLoader`, not for our ring. The first figure averaged the two |
| Deeper queues are slower because of the L3 cache | Unsupported. Even the smallest queue (38.5 MB) exceeds the 24 MB cache, and the difference is 2% |
| The auto-tuner is validated by choosing 1 worker | A fixed rule gives the same answer. Section 5.2 is the real test |
| ViT-B/16 leads by 39.0 points on unseen noisy images | The models had been scored on different images. On the same images the lead is 43.2 points |
| Cascade speed (calculated) and threshold (chosen on test data) | Speed is now measured and the threshold comes from training folds |

Pinning threads to P-cores was re-tested and **confirmed**.

## 8. Limitations

1. **One laptop.** All results outside Section 9 come from one machine. Windows process start-up, memory limits and laptop cooling shape these results. Linux servers may behave differently.
2. **No external medical data.** The common public alternatives overlap with this dataset. High accuracy here does not show that a model would work in a hospital.
3. **Test images resemble training images.** The strict subset reduces this problem but has only 368 images.
4. **No segmentation accuracy.** U-Net was not trained, so we report no Dice or IoU. Swin-UNet, planned in the proposal, was not run.
5. **RUE is adapted.** It uses the whole GPU and a calculated peak, so it should not be compared directly with values from other papers.
6. **Causes that are inferred.** The GIL explanation and GPU paging fit the evidence but were not traced directly.

**Next steps:** make the tuner's memory limit less strict, and make the ring write directly into pinned memory.

## 9. Supplementary Experiment: A Second GPU

The laptop has one GPU, so we ran a separate test on Kaggle with two Tesla T4 GPUs. **The hardware and software differ from the main study, so these numbers must not be compared with the laptop results.**

**Method.** PyTorch DistributedDataParallel (DDP) gives each GPU a copy of the model and its own images, and averages the gradients after every backward pass. We timed 60 training steps after 20 warm-up steps, in FP16, on a fixed random subset of 2,048 training images held in memory. Each of the 8 settings ran 3 times in random order, and all 24 runs finished. We report medians. Power is the total for the GPUs in use, read with `nvidia-smi`.

- **Strong scaling:** the total batch stays at 64 (one GPU with 64, or two with 32 each).
- **Weak scaling:** each GPU keeps a batch of 32.

| Model | Scaling | One GPU, images/s | Two GPUs, images/s | Speedup | Efficiency | PPSE | MBEPR (estimate) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | Strong | 315.1 | 538.6 | 1.71× | 85% | 0.86 | 0.47 |
| ResNet-50 | Weak | 295.1 | 538.6 | 1.83× | 91% | 0.92 | 0.48 |
| ViT-B/16 | Strong | 98.2 | 178.6 | 1.82× | 91% | 0.91 | 0.52 |
| ViT-B/16 | Weak | 92.9 | 178.6 | 1.92× | 96% | 0.96 | 0.50 |

- **Sharing gradients explains much of the lost speed.** We measured it by repeating the two-GPU runs with sharing turned off. It takes 7.0% of each step for ResNet-50 and 6.3% for ViT-B/16. ViT-B/16 shares about 3.6 times as many gradients, but its steps are also about 3 times longer.
- **Strong scaling looks lower because its baseline is faster.** One GPU processes 6 to 7% more images per second with a batch of 64 than with 32.
- **The second GPU costs slightly more power than the speed it adds.** PPSE is speedup divided by the increase in power. Power doubled from about 67 to 133 W, so PPSE is below 1. The paper reports 1.02 for two T4 GPUs with a different model.
- **MBEPR says little here.** It divides bandwidth per GPU by total power, so two equally busy GPUs always give about 0.5. We also estimate it from memory utilisation, because we had no direct bandwidth counter.

**Heat affects these speedups.** The GPUs reached 82 °C and clock speeds fell. The first one-GPU run at batch 64 was the fastest for both models. Against those fastest runs, strong scaling would be 1.62× for ResNet-50 and 1.72× for ViT-B/16. With sharing turned off, ViT-B/16 even reached 2.05× in weak scaling. More than 2× is not expected from two equal GPUs, so the one-GPU baseline was probably slowed by heat. For the same reason we do not claim that one model scales better than the other.

**Limits.** This is one cloud machine, two GPUs and three repeats. We measured speed only and did not test whether training on two GPUs reaches the same accuracy as on one. The full set was run twice because the raw file of the first session was lost. We report the second run. Its speeds were 3 to 10% lower than in the first, and each speedup changed by no more than about 0.06.

## 10. Conclusion

There is no single best worker count. With light preprocessing one worker already feeds the GPU, and for a small job no workers is fastest. With heavy preprocessing the best count rises to 8 or more, and a simple model of stage speeds predicts it well as long as memory allows. On Windows, what each worker loads matters as much as how many there are: our CUDA-free ring buffer ran at 20 workers, where the standard loader failed at 12 and sometimes at 8. FP16 was the largest single GPU gain, and we found no meaningful accuracy cost. In a separate cloud test, a second GPU gave most, but not all, of the ideal doubling in training speed.

---

## References (APA 7th Edition)

Abnar, S., & Zuidema, W. (2020). Quantifying attention flow in transformers. *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, 4190–4197. https://doi.org/10.18653/v1/2020.acl-main.385

Amdahl, G. M. (1967). Validity of the single processor approach to achieving large scale computing capabilities. *Proceedings of the April 18–20, 1967, Spring Joint Computer Conference*, 483–485. https://doi.org/10.1145/1465482.1465560

Bahbouh, A., & Ahmad, I. (2025). Invited paper: Rethinking benchmarks for parallel machine learning techniques: Integrating qualitative and quantitative evaluation metrics. *Proceedings of the Workshop on Advanced Tools, Programming Languages, and Platforms for Implementing and Evaluating Algorithms for Distributed Systems (ApPLIED '25)*, 1–10. https://doi.org/10.1145/3743642.3743649

Cheng, J., Huang, W., Cao, S., Yang, R., Yang, W., Yun, Z., Wang, Z., & Feng, Q. (2015). Enhanced performance of brain tumor classification via tumor region augmentation and partition. *PLoS ONE*, 10(10), e0140381. https://doi.org/10.1371/journal.pone.0140381

Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. *International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/2010.11929

Gustafson, J. L. (1988). Reevaluating Amdahl's law. *Communications of the ACM*, 31(5), 532–533. https://doi.org/10.1145/42411.42415

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 770–778. https://doi.org/10.1109/CVPR.2016.90

Karp, A. H., & Flatt, H. P. (1990). Measuring parallel processor performance. *Communications of the ACM*, 33(5), 539–543. https://doi.org/10.1145/78607.78614

Micikevicius, P., Narang, S., Alben, J., Diamos, G., Elsen, E., Garcia, D., Ginsburg, B., Houston, M., Kuchaiev, O., Venkatesh, G., & Wu, H. (2018). Mixed precision training. *International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1710.03740

Mohan, J., Phanishayee, A., Raniwala, A., & Chidambaram, V. (2021). Analyzing and mitigating data stalls in DNN training. *Proceedings of the VLDB Endowment*, 14(5), 771–784. https://doi.org/10.14778/3446095.3446100

Nickparvar, M. (2021). *Brain Tumor MRI Dataset* [Data set]. Kaggle. https://doi.org/10.34740/KAGGLE/DSV/2645886

Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *Medical Image Computing and Computer-Assisted Intervention (MICCAI)*, 234–241. https://doi.org/10.1007/978-3-319-24574-4_28

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 618–626. https://doi.org/10.1109/ICCV.2017.74
