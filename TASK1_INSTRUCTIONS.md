# Task 1 - Multimodal Item Embedding (how to run)

Goal: produce NEW 128-d item embeddings. The organizers' FIXED CTR model (in the Codabench
starting kit) is then retrained with your embeddings; its validation AUC and test pCTR are what count.

Rules: only the provided data; open-source models only; embedding model trained separately from the
CTR model (no end-to-end); do not modify the official CTR model code (hyper-parameters only).

## What the script uses (all provided)
- txt_emb_BERT (768-d) and img_emb_CLIPRN50 (1024-d) from item_raw_feature.parquet
- item_tags from item_info.parquet
- user histories in train.parquet (item_seq) to learn which items go together. No valid/test labels used.

## Commands (cmd, venv active, inside mmctr_project)

1) Fast baseline (PCA of BERT+CLIP -> 128-d), about 1-3 minutes on CPU:
    python task1_embeddings.py --data MicroLens_1M_x2 --method pca --out MicroLens_1M_x2_pca --make_dataset

2) Better embeddings (contrastive item tower trained on user histories). Works on CPU but is slow;
   use Colab/Kaggle GPU if possible:
    python task1_embeddings.py --data MicroLens_1M_x2 --method contrastive --out MicroLens_1M_x2_con --make_dataset
   CPU-friendly smaller run:
    python task1_embeddings.py --data MicroLens_1M_x2 --method contrastive --n_pairs 500000 --epochs 1 --out MicroLens_1M_x2_con --make_dataset

Each run writes <out>/item_info.parquet (same schema, row 0 = zero padding row, kept as the README requires).
--make_dataset also copies train/valid/test so <out> is a full drop-in dataset folder.

## Evaluate the embeddings
A) OFFICIAL (needed for a real Task 1 submission):
   Download the starting kit from the Codabench Files tab, replace its item_info.parquet with yours,
   retrain the provided CTR model with its own script, and submit the pCTR file it produces.
   (I have not seen that kit, so follow its README for the exact commands and submission format.)

B) QUICK COMPARISON with my stand-in CTR model (NOT the official one; only to compare your embedding variants):
    python task2_ctr.py --data MicroLens_1M_x2_pca --epochs 6 --out sub_pca
    python task2_ctr.py --data MicroLens_1M_x2_con --epochs 6 --out sub_con
   Compare the "best valid AUC" lines. Keep the embedding set with the higher AUC, then run it through (A).
   Baseline to beat: the same command on the original MicroLens_1M_x2 folder.

## Tuning ideas
--w_img 0.5 / 2.0 (image vs text weight), --tau 0.05 / 0.1, --hidden 1024, --epochs 3, --n_pairs 4000000.
Task 1 & 2 combined: use your best embeddings, then improve the CTR model with task2_ctr.py (two separate models).
