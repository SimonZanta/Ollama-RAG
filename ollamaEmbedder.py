import json

import numpy as np
import requests

from config import OLLAMA_URL

with open('ollamaChunks.json') as f:
    chunks = json.load(f)
    chunksParsed = ['search_document: ' + c['text'] for c in chunks]

r = requests.post(OLLAMA_URL + '/api/embed',
            json={"model": "nomic-embed-text", "input": chunksParsed})

vectors = r.json()["embeddings"]

v = np.array(vectors)
v = v / np.linalg.norm(v, axis=1, keepdims=True)

np.save("ollamaVectors.npy", v)   # save
