# Four-Level Parallelism on a Brain Tumor MRI Pipeline

CSE 449, Group 14: Hasnain Ashraf (24241162), Shahed Parvez Kallol (23101263)

We measure where parallelism helps, and where it does not, when MRI scans are preprocessed on the
CPU and classified on the GPU of one Windows laptop (i7-13700H, RTX 4060 8 GB). The MRI task is the
workload; the subject is parallelism.

| Level | What is compared | Code | Results |
| :--- | :--- | :--- | :--- |
| L1 CPU | serial, threads, processes, C++/OpenMP | `src/preprocess.py`, `cpp/` | `results/stage1_cpu.csv`, `stage8_affinity.csv` |
| L2 pipeline | sequential, PyTorch DataLoader, own shared-memory ring | `src/pipeline.py`, `src/shm_worker.py` | `results/stage2_pipeline.csv` |
| L3 GPU | batch size, FP32/FP16, stream overlap, GPU preprocessing | `src/gpu_bench.py` | `results/stage3_gpu.csv`, `stage8_overlap.csv` |
| L4 concurrency | several processes vs several streams on one GPU | `src/gpu_bench.py` | `results/stage3_concurrency.csv` |
| Auto-tuner | predicted vs measured best worker count | `src/autotuner.py` | `results/stage4_*.csv`, `stage8_tuner_*.csv` |

**Start with** [the report](report/CSE449_Group14_Final_Report.md). Every number is traced in
[the tables](report/MASTER_TRACEABILITY_TABLES.md). New to the
project? Read [the study guide](PROJECT_GUIDE.md). Sessions [8](audits/SESSION_08_AUDIT.md) and
[9](audits/SESSION_09_AUDIT.md) record what was re-tested, corrected and added.

## Run it

```powershell
pip install -r requirements.txt
powershell -File cpp/build.ps1        # needs MinGW-W64 g++ with OpenMP
python -m pytest bench -q
```

Download the Kaggle dataset `mohamadabouali1/mri-brain-tumor-dataset-4-class-7023-images` (139 MB, MIT)
and extract it into `data/raw/`. Paths must match `data/manifest.csv`. Dataset and model weights are not
in Git.

Benchmarks append to CSV files and skip rows that already exist. Run one at a time, plugged in:

```powershell
python bench/stage1_cpu.py            # stages 0 to 5 follow the same pattern
python bench/stage8_affinity.py       # CPU scaling re-check
python bench/stage8_systems.py overlap
python bench/stage8_systems.py tuner  # auto-tuner on a CPU-heavy workload
python bench/stage8_ring.py           # ring buffer with many workers
python bench/stage8_jobsize.py        # best worker count vs job size
python bench/stage8_oof.py train      # then: analyze, cascade
python bench/stage9_scaling.py        # clean scaling curve for ET_slope
python bench/stage9_tuner.py          # tuner with a memory limit
python bench/stage9_metrics.py        # RUE and ET_slope, no timing
```
