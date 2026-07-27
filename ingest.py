"""
ingest.py
Embeds all images in data/images/ using CLIP and stores them in ChromaDB.
Run this once before starting the app.
"""

import os
import chromadb
from sentence_transformers import SentenceTransformer
from PIL import Image
from tqdm import tqdm

IMAGES_DIR = "data/images"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "fashion_items"

# load the pretrained CLIP model
print("Loading CLIP model...")
model = SentenceTransformer("clip-ViT-B-32")

# connect to chromadb (saves to disk so we don't lose it on restart)
client = chromadb.PersistentClient(path=CHROMA_DIR)
collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}  # cosine similarity works best with CLIP
)

# get list of already stored images so we don't embed them again
existing_ids = []
if collection.count() > 0:
    existing_ids = collection.get()["ids"]

# get all image files from the folder
all_files = os.listdir(IMAGES_DIR)
image_files = []
for f in all_files:
    if f.lower().endswith((".jpg", ".jpeg", ".png")):
        image_files.append(f)

print(f"Found {len(image_files)} images total")

# only embed new images
new_files = []
for f in image_files:
    path = os.path.join(IMAGES_DIR, f)
    if path not in existing_ids:
        new_files.append(f)

print(f"{len(new_files)} new images to embed")

# process in small batches so it's not too slow and doesn't crash on memory
batch_size = 32

for i in tqdm(range(0, len(new_files), batch_size)):
    batch_files = new_files[i:i + batch_size]

    images = []
    paths = []
    for f in batch_files:
        path = os.path.join(IMAGES_DIR, f)
        try:
            img = Image.open(path).convert("RGB")
            images.append(img)
            paths.append(path)
        except Exception as e:
            print(f"Could not open {f}: {e}")

    if len(images) == 0:
        continue

    # get embeddings for this batch
    embeddings = model.encode(images)
    embeddings = embeddings.tolist()

    # store in chromadb
    metadatas = []
    for f in [os.path.basename(p) for p in paths]:
        metadatas.append({"filename": f})

    collection.add(
        ids=paths,
        embeddings=embeddings,
        metadatas=metadatas
    )

print(f"Done! Collection now has {collection.count()} images stored.")