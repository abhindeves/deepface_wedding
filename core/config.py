# core/config.py

# Path to the directory containing the collection of images to be indexed.
COLLECTION_PATH = "data/collection_images"

# Path to the directory where the FAISS index and the corresponding map file will be stored.
INDEX_PATH = "data/indexed_files"

# The name of the FAISS index file.
INDEX_FILE = "face_index.bin"

# The name of the file that maps the index to the image file paths.
MAP_FILE = "index_map.pkl"

# The name of the face recognition model to be used for generating embeddings.
MODEL_NAME = "ArcFace"

# The similarity threshold for considering two faces as a match.
SIMILARITY_THRESHOLD = 0.6

# The default distance threshold for the CLI search command.
DEFAULT_SEARCH_THRESHOLD = 20.0
