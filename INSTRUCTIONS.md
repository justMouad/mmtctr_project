# How to implement and submit - MM-CTR Challenge (Task 2)

Challenge page : https://erel-mir.github.io/challenge/mmctr-track2/
Codabench page : https://www.codabench.org/competitions/5372/
Goal           : predict click probability (pCTR) for every row of test_unlabeled.parquet. Metric = AUC.

---------------------------------------------------------------
## STEP 0 - What you need
- Python 3.9+ (check: `python --version`)
- A GPU is strongly recommended (3.6M training rows). Free options: Kaggle Notebooks or Google Colab.
- ~5 GB free disk, 16 GB RAM recommended.

## STEP 1 - Get the data (you already did this)
    modelscope download --dataset reczoo/MicroLens_1M_x2
The file is cached at:
    C:\Users\<you>\.cache\modelscope\datasets\reczoo--MicroLens_1M_x2\snapshots\master\MicroLens_1M_x2.zip
Unzip it. You must end up with a folder `MicroLens_1M_x2` containing:
    train.parquet, valid.parquet, test_unlabeled.parquet, item_info.parquet, item_raw_feature.parquet, README
(item_raw_feature.parquet is NOT used in Task 2.)

## STEP 2 - Set up the project folder
Unzip this project. Put the `MicroLens_1M_x2` folder inside it, so you have:

    mmctr_project/
        task2_ctr.py
        MMCTR_Task2.ipynb
        requirements.txt
        INSTRUCTIONS.md
        MicroLens_1M_x2/   <-- your data

## STEP 3 - Install packages (PowerShell, inside mmctr_project)
    python -m venv venv
    .\venv\Scripts\Activate.ps1
    pip install -r requirements.txt
If PowerShell blocks the activation script:
    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
GPU users on Windows: install the CUDA build of torch from https://pytorch.org/get-started/locally/
(choose Pip + CUDA, copy the command they give you). Check with:
    python -c "import torch; print(torch.cuda.is_available())"

## STEP 4 - Smoke test (2-5 minutes)
    python task2_ctr.py --data MicroLens_1M_x2 --max_rows 200000 --epochs 1 --out submission_test
It should print the data sizes, one epoch line with a valid AUC, and write submission_test/prediction.csv.
If this works, everything is set up correctly.

## STEP 5 - Full training
    python task2_ctr.py --data MicroLens_1M_x2 --epochs 6 --out submission
Each epoch prints:  train loss | valid AUC.
The best epoch (by validation AUC) is kept automatically and used for the test predictions.
Output: submission/prediction.csv and submission/submission.zip

## STEP 6 - Check the file format BEFORE uploading
1. On Codabench open the "Files" tab and download the starting kit / sample submission.
2. Compare its column names with ours. Default here: `ID`, `Task2`.
3. If different, rerun with:  --col_name <their_name>   (or edit the CSV header).
4. The CSV must have exactly 379,142 rows (one per test ID).

## STEP 7 - Upload
Codabench -> your competition page -> "My Submissions" -> upload `submission/submission.zip`.
(5 submissions per day are allowed.) Check the leaderboard / scoring log.

## STEP 8 - Improve your AUC (try one change at a time)
| Option           | Try                      | Why                                   |
|------------------|--------------------------|---------------------------------------|
| --no_user        | add the flag             | user-id embedding may overfit         |
| --dim            | 32 / 64 / 128            | model size                            |
| --drop           | 0.1 / 0.2 / 0.3          | regularisation                        |
| --lr             | 5e-4 / 1e-3 / 2e-3       | learning rate                         |
| --epochs         | 4 - 10                   | training length (early stopping on)   |
| --seed           | several values           | variance check                        |
Keep the setting with the best validation AUC.

Ideas for editing the model in task2_ctr.py (class Net): replace the DIN attention with a small
Transformer over the history, add a cross network (DCN-v2), change the MLP width/depth.

## Rules to respect (Task 2)
- Only the provided data and features (no item_raw_feature, no external data).
- ONE neural network, trained end-to-end. No ensembles, no tree models (XGBoost/LightGBM).
- No pretrained large model used directly for CTR prediction.
- Prizes ended in 2025; the portal stays open for research.

## Running on Kaggle / Colab (no local GPU)
1. Upload MicroLens_1M_x2.zip as a dataset (Kaggle) or to Drive (Colab); unzip it.
2. Upload task2_ctr.py and MMCTR_Task2.ipynb.
3. Turn on the GPU runtime (Colab: Runtime > Change runtime type; Kaggle: Settings > Accelerator).
4. In the notebook set DATA to the data path and run all cells.
5. Download submission/submission.zip and upload it to Codabench.

## Troubleshooting
- "CUDA out of memory": lower `--bs 2048` and/or `--dim 32`.
- "MemoryError" when loading: close other programs, or use Kaggle/Colab; test with `--max_rows`.
- "FileNotFoundError ... item_info.parquet": wrong `--data` path.
- Very slow: you are on CPU. Use a GPU runtime.
- Codabench rejects the file: wrong zip layout or column names (see STEP 6). prediction.csv must be at the
  zip root, not inside a folder.
