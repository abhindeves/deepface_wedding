# core/vector_indexer.py

import os
import pickle
import faiss
import numpy as np
from core import config

class VectorIndexer:
    def __init__(self):
        self.index_path = os.path.join(config.INDEX_PATH, config.INDEX_FILE)
        self.map_path = os.path.join(config.INDEX_PATH, config.MAP_FILE)
        self.index = None
        self.index_map = []
        self.load()

    def create_index(self, embeddings, image_paths):
        # Dimension of the embeddings
        d = embeddings.shape[1]
        # Using a flat index with L2 distance
        self.index = faiss.IndexFlatL2(d)
        self.index.add(embeddings)
        self.index_map = image_paths

    def add_embeddings(self, new_embeddings, new_image_paths):
        if self.index is None:
            # If no index exists, create a new one
            self.create_index(new_embeddings, new_image_paths)
        else:
            # Add new embeddings to the existing index
            self.index.add(new_embeddings)
            # Extend the existing index map
            self.index_map.extend(new_image_paths)

    def save(self):
        # Ensure the directory exists
        os.makedirs(config.INDEX_PATH, exist_ok=True)
        # Save the FAISS index
        faiss.write_index(self.index, self.index_path)
        # Save the index map
        with open(self.map_path, "wb") as f:
            pickle.dump(self.index_map, f)

    def load(self):
        if os.path.exists(self.index_path) and os.path.exists(self.map_path):
            self.index = faiss.read_index(self.index_path)
            with open(self.map_path, "rb") as f:
                self.index_map = pickle.load(f)

    def search(self, query_embedding, similarity_threshold=None):
        if self.index is None:
            return []

        # Step 1: Find the single closest embedding to the query to establish identity.
        distances, indices = self.index.search(np.array([query_embedding]), k=1)

        # If the closest match isn't within the strict SIMILARITY_THRESHOLD, the person isn't confidently in the index.
        if not indices.size or distances[0][0] > config.SIMILARITY_THRESHOLD:
            return []

        # Get the index of the best match and ensure it's a standard Python int
        best_match_index = int(indices[0][0])

        # Get the actual embedding vector of the best match from the index
        identity_embedding = self.index.reconstruct(best_match_index).reshape(1, -1)

        # Step 2: Search for ALL embeddings and return them ranked by similarity.
        distances, indices = self.index.search(identity_embedding, k=self.index.ntotal)

        results = []
        for i, dist in zip(indices[0], distances[0]):
            # Apply threshold if provided
            if similarity_threshold is None or dist <= similarity_threshold:
                results.append((self.index_map[i], float(dist)))
        
        return results
