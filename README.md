# MM-CTR Challenge - Task 2 (Multimodal CTR Prediction)

Challenge: https://erel-mir.github.io/challenge/mmctr-track2/
Codabench: https://www.codabench.org/competitions/5372/
Metric: AUC. Rules: one neural network, end-to-end, only the provided features and data split.

## Files
- `task2_ctr.py`   : training + prediction script (DIN-style attention CTR model)
- `MMCTR_Task2.ipynb` : notebook version (run locally, Colab or Kaggle)
- `requirements.txt`

## Data layout
Unzip `MicroLens_1M_x2.zip` so you have a folder `MicroLens_1M_x2/` containing
`train.parquet, valid.parquet, test_unlabeled.parquet, item_info.parquet`.
(`item_raw_feature.parquet` is NOT used: Task 2 forbids extra features.)

## Run
    pip install -r requirements.txt
    python task2_ctr.py --data MicroLens_1M_x2 --max_rows 200000 --epochs 1   # smoke test
    python task2_ctr.py --data MicroLens_1M_x2 --epochs 6                     # full run

Output: `submission/prediction.csv` and `submission/submission.zip`.
Check the column names against the sample submission in the Codabench starting kit
(default columns: `ID`, `Task2`; change with `--col_name`).

## Tuning options
`--no_user` (drop user-id embedding), `--dim 128`, `--drop 0.3`, `--lr 5e-4`, `--epochs`, `--patience`.

## License
MIT (winners of the challenge must open-source under MIT or Apache-2.0).

## Task 1, Colab and report (added)
- `task1_embeddings.py` : new 128-d item embeddings (see TASK1_INSTRUCTIONS.md)
- `MMCTR_Colab.ipynb`   : full Colab workflow (Task 2, Task 1, comparison, report)
- `make_report.py`      : logging helpers + report generator (report/report.html, report.md)
