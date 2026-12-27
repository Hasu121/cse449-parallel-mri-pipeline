# Running the 2x T4 experiment on Kaggle

Upload one file: `CSE449_Group14_T4x2_DDP.ipynb`. It contains all the code and runs in the browser, so any computer works. `ddp_bench.py` here is a copy of the code inside it, for reading.

## Steps
1. Sign in to **your own** Kaggle account. The GPU option may need phone verification.
2. **Create > New Notebook**, then **File > Import Notebook**, and choose the `.ipynb`.
3. **Settings > Accelerator > GPU T4 x2.** Check that your remaining weekly GPU hours are enough.
4. **Add Input**, search for `mohamadabouali1/mri-brain-tumor-dataset-4-class-7023-images`, and add it.
5. Run sections 1 to 3. Go on only if the quick check passes and every row has a value for `power_w_total`.
6. In section 4, choose the settings and write down your guess **before** running section 5.
7. Run sections 5 and 6, then write section 7 in your own words.
8. To run everything in the background and keep the files, use **Save Version > Save & Run All** with GPU T4 x2 selected instead of running section 5 yourself.
9. Download `external_t4x2/ddp_scaling_power.csv` and `ddp_scaling.png` from the Output panel.

## If something goes wrong
| Problem | What to do |
| :--- | :--- |
| "Two GPUs are needed" | Set the accelerator to GPU T4 x2; one T4 or a P100 will not work |
| "no Training/<class>/*.jpg" | The dataset is not attached (step 4) |
| A row says `OOM` | Keep it. It is a result: that batch does not fit in memory |
| A row says `ERROR` | Read `error_msg`. Keep the file, fix the cause, and use a new CSV name for the next try |
| The session stopped | Unsaved files may be lost, so download the CSV as soon as the run ends |
