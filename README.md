# Four Levels of Parallelism in a Brain Tumor MRI Pipeline

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.9%20%2B%20CUDA%2013.0-ee4c2c?logo=pytorch&logoColor=white)
![OpenMP](https://img.shields.io/badge/C%2B%2B-GCC%2013.1%20OpenMP-00599C?logo=cplusplus&logoColor=white)
![Platform](https://img.shields.io/badge/OS-Windows%2011-0078D6)

**CSE 449, Parallel and Distributed Computing, Group 14**  
Hasnain Ashraf (`24241162`), Shahed Parvez Kallol (`23101263`)

Adding workers to a deep learning pipeline helps only while the stage being parallelised is the slowest one. We measure **where parallelism helps, where it stops helping, and whether the right worker count can be predicted**, using brain tumor MRI classification as the workload. The main study runs on one Windows laptop. A separate test on Kaggle adds a second GPU.

## Start here

| | |
| :--- | :--- |
| [Final report (PDF)](submission/CSE449_Group14_Final_Report.pdf) | Methods, results, corrections and limits |
| [Presentation](submission/CSE449_Group14_Presentation.pptx) | 13 slides with speaker notes |
| [Walkthrough notebook](CSE449_Group14_Walkthrough.ipynb) | The whole project in one place, already run: data, code, plots and results |
| [Two-GPU notebook](kaggle/CSE449_Group14_T4x2_DDP_executed.ipynb) | The Kaggle experiment, already run |
| [Study guide](PROJECT_GUIDE.md) | The concepts and metrics explained with examples |
| [Measurements](results) | The CSV and JSON files behind every result |

## Main results

![CPU scaling, and pipeline speed with heavy denoising](figures/stage8_systems.svg)

| Level | What we compared | What we found |
| :--- | :--- | :--- |
| **L1: CPU** | Serial, threads, processes, C++/OpenMP | Threads are best up to 6 workers, then lose 38% by 12. Processes scale to 20 workers (7,730 images/s). |
| **L2: Pipeline** | Sequential, PyTorch `DataLoader`, our shared-memory ring buffer | One worker is enough for light preprocessing. With heavy denoising, our ring runs at 20 workers and is 47% faster than the best `DataLoader` setting (459 against 313 images/s). With 8 workers each, they are about equal. |
| **L3: GPU** | Batch size, FP32/FP16, transfer overlap, GPU preprocessing | FP16 is 2.25 to 2.9 times faster than FP32 at batch sizes 32 and 64, with matching predictions on at least 1,091 of 1,092 test images. |
| **L4: Concurrency** | Several models on one GPU, as processes or streams | Helps mainly at batch size 1. Going from one U-Net process to three, near the memory limit, speed falls from 172 to 118 images/s. |

- **Predicting the worker count:** our auto-tuner was within 1.4% of the best in 4 of 6 heavy cases. Its other two choices could not run. With a memory limit added, every choice ran on a new workload, at a cost of up to 21% of the speed.
- **Speed against robustness:** on the same unseen noisy images, ViT-B/16 beats ResNet-50 by 43.2 Macro-F1 points but is 2.6 times slower. A cascade of the two reaches 874 images/s on clean images, 2.5 times faster than ViT-B/16.

### Supplementary: a second GPU

PyTorch DDP training on Kaggle with two Tesla T4 GPUs, 24 runs, medians. Different hardware, so **not comparable with the laptop results**.

| Model | Speedup, same total batch (64) | Speedup, same batch per GPU (32) | Time spent sharing gradients | PPSE |
| :--- | ---: | ---: | ---: | ---: |
| ResNet-50 | 1.71× | 1.83× | 7.0% | 0.86 / 0.92 |
| ViT-B/16 | 1.82× | 1.92× | 6.3% | 0.91 / 0.96 |

PPSE is speedup divided by the increase in power (Bahbouh & Ahmad, 2025). GPU heat may make these speedups slightly high.

## Repository layout

```text
├── CSE449_Group14_Walkthrough.ipynb   # Start here
├── src/        # Preprocessing, pipeline, ring buffer, models, auto-tuner, metrics
├── cpp/        # C++/OpenMP preprocessing
├── bench/      # Benchmark scripts, plots and tests
├── kaggle/     # Two-GPU experiment: executed notebook, blank notebook, code, guide
├── data/       # Image list and data splits (the images are not included)
├── results/    # Measurements as CSV and JSON; external_t4x2/ holds the Kaggle data
├── figures/    # Plots
└── submission/ # Final report (PDF) and presentation
```

## Run it yourself

**Setup used:** Intel i7-13700H (20 threads), 32 GB RAM, RTX 4060 Laptop GPU (8 GB), Windows 11, Python 3.13.3, PyTorch 2.9.0 with CUDA 13.0, GCC 13.1. Speeds will differ on other machines.

**1. Install and build** (needs MinGW-W64 `g++` with OpenMP)
```powershell
pip install -r requirements.txt
powershell -File cpp/build.ps1
```

**2. Get the images.** Download the Kaggle dataset `mohamadabouali1/mri-brain-tumor-dataset-4-class-7023-images` and extract it into `data/raw/`, so that the paths match [data/manifest.csv](data/manifest.csv).

**3. Run the tests**
```powershell
python -m pytest bench -q
```

**4. Run a benchmark.** Each script in `bench/` covers one experiment, for example:
```powershell
python bench/stage1_cpu.py          # L1: CPU
python bench/stage2_pipeline.py     # L2: pipeline
python bench/stage3_gpu.py          # L3: GPU
python bench/stage3_concurrency.py  # L4: concurrency
```
**Our finished results are included, and the scripts skip runs that are already there, so these commands measure nothing new at first.** To measure your own machine, work in a separate copy of the repository and move the matching files (for example `results/stage1_cpu.csv`) out of `results/` first. Do not mix your rows with ours. Run one script at a time, on mains power.

**5. Two-GPU experiment.** This runs on Kaggle, not on the laptop. Follow [kaggle/GUIDE.md](kaggle/GUIDE.md).

## Limits

- **One laptop and one cloud machine.** Windows start-up costs, memory limits and cooling shape the laptop results.
- **No external medical data.** 66.3% of the test images closely resemble a training image, so high accuracy here does not show that a model would work in a hospital. On a stricter set of 368 test images, Macro-F1 is 99.1 for ResNet-50 and 97.9 for ViT-B/16. That set depends on the similarity cut-off, and the images have no patient IDs, so some overlap may remain.
- **Heat.** The laptop GPU passed 80 °C in 494 of 630 runs in the main tests, up to 91 °C.
- **No segmentation scores.** The dataset has no tumor masks, so U-Net is used only to measure speed. Swin-UNet was not run.
- **The two-GPU test measures speed only,** not accuracy.

## Main references

- Bahbouh, A., & Ahmad, I. (2025). Rethinking benchmarks for parallel machine learning techniques. *ApPLIED '25*. https://doi.org/10.1145/3743642.3743649
- Nickparvar, M. (2021). *Brain Tumor MRI Dataset*. Kaggle. https://doi.org/10.34740/KAGGLE/DSV/2645886
