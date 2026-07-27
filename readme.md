# Fashion Recommender System

A visual search app that finds visually similar fashion items using CLIP embeddings and ChromaDB.

## How it works

1. `ingest.py` embeds all images in `data/images/` using a pretrained CLIP model (`clip-ViT-B-32`) and stores the vectors in ChromaDB.
2. `app.py` is a Streamlit app — upload an image, it gets embedded the same way, and ChromaDB returns the top 5 most visually similar items using cosine similarity.

## Tech stack

Python, CLIP (via Sentence Transformers), ChromaDB, Streamlit

## Dataset

[Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) — Kaggle. A subset of ~2,000 images was used for this project (not included in this repo).

## Setup

```bash
pip install -r requirements.txt

# add images to data/images/, then run:
python ingest.py

# start the app:
streamlit run app.py
```

## Notes

- Embeddings are frozen/pretrained CLIP — no model training involved.
- Deduplication is handled in `ingest.py`, so re-running it only embeds new images.
- This is a prototype demonstrating the core retrieval pattern (embedding + vector search) used in production visual search systems, not a production-scale deployment.