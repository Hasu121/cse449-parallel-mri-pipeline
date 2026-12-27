# CSE 449 Group 14: Slides, Speaker Notes and Q&A

**Title:** Four Levels of Parallelism in a Brain Tumor MRI Pipeline on One Windows Workstation
**Presenters:** Hasnain Ashraf (`24241162`), Shahed Parvez Kallol (`23101263`)
**Length:** 13 slides, about 13 minutes, plus questions

---

### Slide 1: When do more workers help?
- Pipeline: read, preprocess (CPU), copy, run model (GPU)
- Question: which mix of parallelism is fastest, and can we predict it?
- One laptop: i7-13700H, RTX 4060 8 GB, Windows 11
- **Say:** "People often set eight workers and hope. We measured when extra workers help, when they hurt, and whether you can know in advance. MRI classification is our workload. Parallelism is our subject."

### Slide 2: Four levels
- L1 CPU: serial, threads, processes, OpenMP
- L2 pipeline: sequential, DataLoader, our shared-memory ring
- L3 GPU: batch, FP16, overlap, GPU preprocessing
- L4 concurrency: several models on one GPU
- **Say:** "We test each level alone, then combine them. Every setting ran at least three times in random order, and failures are recorded, not dropped."

### Slide 3: Checking the data
- 10,936 images, 465 exact duplicates removed, 10,471 left
- 97.5% of the corrupted images are altered training images
- 66.3% of test images closely resemble a training image
- **Say:** "The data needed care. Many test images look like training images, so we also report a strict subset of 368 with no close match."

### Slide 4: L1, threads or processes?
- **Figure:** `../figures/stage8_systems.svg` (left)
- Threads: best up to 6 workers, then lose 38% by 12
- P-core pinning recovers most of that (+48%)
- Processes scale to 20 workers: 7,730 images/s
- **Say:** "Threads win at small counts. Past six they interfere with each other. On the same efficiency cores, processes are faster than threads, so the problem is sharing one process, not only slow cores. The Python lock is the likely cause."

### Slide 5: L2, overlapping CPU and GPU
- **Figure:** `../figures/stage2_throughput_and_gpu_idle.svg`
- One worker cuts GPU idle time from 45% to 4% (ResNet-50)
- Our ring starts 3.9× faster at 6 workers (5.0 s against 19.4 s)
- It is about 6% slower in steady state
- **Say:** "On Windows every DataLoader worker loads CUDA, about three seconds each. Our workers do not. We pay a little steady speed because of one extra copy."

### Slide 6: L3, using one GPU well
- **Figure:** `../figures/stage3_l3a_batch_precision.svg`
- FP16: 2.5 to 2.9× faster at large batches
- Transfer overlap: +4.6%, close to the 5% limit
- GPU preprocessing: +16.6%, mostly CPU work avoided
- **Say:** "FP16 is the big win. Overlap can only hide the copy time, which is about five percent of a batch, and we got nearly all of it."

### Slide 7: L4, sharing one GPU
- **Figure:** `../figures/stage3_l4_latency_and_vram.svg`
- Helps mainly at batch size 1
- Three U-Net processes near the memory limit: p99 latency 0.65 to 3.2 s
- **Say:** "Sharing helps when one stream cannot fill the GPU. Near the memory limit there is no error, just a sudden slowdown. The likely cause is Windows moving GPU memory into system RAM."

### Slide 8: Best worker count depends on the job
- Light workload: the tuner always picks 1 worker, so a fixed rule does as well
- 1,000 images: no workers is best
- Long jobs: 2 or more workers catch up
- **Say:** "This surprised us. For small jobs the sequential version wins, because start-up costs more than it saves."

### Slide 9: Heavy preprocessing, a real test
- **Figure:** `../figures/stage8_systems.svg` (right)
- Added denoising; predictions saved before running
- Tuner within 1.4% of the best in 4 of 6 cases; its other 2 picks could not run
- DataLoader fails at 12 workers; our ring runs at 20 (47% faster on heavy denoising)
- **Say:** "This is our main result. When CPU work is heavy, using one worker loses up to 80 percent. The tuner finds the right count, but it ignores memory, and twice it chose 12 workers, which DataLoader cannot start here. Our ring buffer can. We then gave the tuner a memory limit. On a new workload every choice ran, but it was cautious and lost up to 21 percent of the speed."

### Slide 10: Speed against robustness
- **Figure:** `../figures/stage8_models.svg` (left)
- Clean images: ResNet-50 is 0.7 points better
- Noisy images: ViT-B/16 is 43.2 points better
- Same images, never seen in training
- **Say:** "ResNet is 2.6 times faster but breaks under noise. We first compared the models on different images, noticed the mistake, and repeated it fairly. The conclusion held."

### Slide 11: Cascade
- **Figure:** `../figures/stage8_models.svg` (right)
- ResNet-50 first; unsure images go to ViT-B/16
- Clean: 874 images/s, 2.5× faster than ViT-B/16
- Corrupted: 455 images/s, about 3 points below ViT-B/16
- **Say:** "The cascade gives most of ViT's robustness at higher speed. These speeds are measured, and the threshold was not chosen on test data."

### Slide 12: Supplementary, a second GPU
- Separate test on Kaggle with two Tesla T4 GPUs; not compared with the laptop
- Speedup 1.71 to 1.83× for ResNet-50, 1.82 to 1.92× for ViT-B/16
- Sharing gradients takes 6 to 7% of each step
- Power doubles, so PPSE is 0.86 to 0.96
- Heat slowed some one-GPU runs, so the speedups may be slightly high
- **Say:** "Our laptop has one GPU, so we tested a second one on Kaggle. Two GPUs train almost twice as fast, but not quite, partly because they must share gradients at every step. This measures speed only, not accuracy, and the hardware is different, so we keep it apart from our main results."

### Slide 13: What we learned
- No single best worker count
- What a worker loads limits how many can run
- Re-testing changed several of our first conclusions
- Limits: main study on one laptop, no external medical data, no segmentation accuracy
- **Say:** "The right amount of parallelism depends on the workload, the job size and memory. And checking our own results was worth it. Thank you."

---

## Likely Questions

1. **Why not just use 8 workers?** In steady state 8 is often fine. It takes 25 to 37 seconds to start with DataLoader, so it is a poor choice for short jobs.
2. **What is new here?** The ring buffer with CUDA-free workers, a tuner tested with predictions saved first, and measured limits on when each kind of parallelism helps.
3. **Why did the tuner pick settings that fail?** The first version modelled speed, not memory. We added a memory limit and tested it on a new workload. Every choice ran, but the limit was a little too strict.
4. **How sure are you about the GIL?** Processes and threads used the same cores and gave different speeds, so in-process sharing is the cause. The GIL is the likely part, but we did not trace it.
5. **Is accuracy near 99% realistic?** Not for a hospital. Many test images resemble training images, and we have no external data.
6. **Why is C++ slower than Python here?** Python calls OpenCV, which is highly optimised. Our C++ uses a simple image decoder. It scales well but starts from a slower base.
7. **What are RUE and ET_slope?** RUE is the share of the GPU's peak speed or memory in use. ET_slope is how fast efficiency falls each time workers double: about −14 points for processes and −22 for threads. We checked our ET_slope code against the example in the paper.
8. **Why no segmentation scores?** This dataset has no tumor masks. U-Net is a speed workload only.
9. **Why is the two-GPU speedup not 2×?** The GPUs average their gradients after every step, which takes 6 to 7% of the time. In strong scaling, the one-GPU baseline also uses a larger, more efficient batch.
10. **What is PPSE?** Speedup divided by the increase in power. Below 1 means the second GPU added slightly more power than speed.
11. **Why is ViT more robust?** We measured that it is, not why. The two models differ in pretraining as well as architecture.

---

## Backup Figures

**Current:** `../figures/stage1_karp_flatt_and_startup.svg`, `../figures/stage1_schedules_chunksize_storage.svg`, `../figures/stage1_weak_scaling.svg`, `../figures/stage2_cold_disk_and_startup.svg`, `../figures/stage2_queue_depth_latency.svg`, `../figures/stage2_stage_breakdown.svg`, `../figures/stage3_l4_throughput.svg`, `../figures/stage4_sweep_curves.svg`, `../figures/stage4_e2e_vs_steady_tax.svg`, `../figures/stage4_autotuner_parity.svg`, `../figures/stage5_cv_and_test_metrics.svg`, `../figures/stage5_confusion_and_robustness.svg`, `../figures/stage5_explainability.svg`, `../figures/stage6_5_autotuner_v1_vs_v2.svg`

**Do not present (replaced by Session 8, kept for the record):** `../figures/stage1_strong_scaling.svg` and `../figures/stage1_pcore_vs_unpinned.svg` (process curves), `../figures/stage3_l3b_l3c_overlap_offload.svg` (overlap gain), `../figures/stage6_5_unseen_robustness_and_cascade.svg` (different images per model, calculated speeds)
