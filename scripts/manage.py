# scripts/manage.py

import os
import click
import numpy as np
from glob import glob
import time

# Suppress TensorFlow logging messages
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress info and warning messages
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0' # Disable oneDNN custom operations warnings

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.face_embedder import FaceEmbedder
from core.vector_indexer import VectorIndexer
from core import config

embedder = FaceEmbedder()
indexer = VectorIndexer()

@click.group()
def cli():
    """Management CLI for the Face Search System"""
    pass

@cli.command()
def index():
    """Indexes all images in the collection directory."""
    click.echo("Starting to index all images...")
    
    image_files = glob(os.path.join(config.COLLECTION_PATH, "*.[jJ][pP][gG]")) + \
                  glob(os.path.join(config.COLLECTION_PATH, "*.[jJ][pP][eE][gG]")) + \
                  glob(os.path.join(config.COLLECTION_PATH, "*.[pP][nN][gG]"))

    # Get already indexed image paths from the current index_map
    # The index_map stores (image_path, face_index_in_image)
    # We only care about the image_path for checking if it's already processed
    already_indexed_image_paths = {item[0] for item in indexer.index_map}

    new_embeddings = []
    new_image_paths = []
    processed_count = 0
    skipped_count = 0

    with click.progressbar(image_files, label="Processing images") as bar:
        for image_path in bar:
            # Check if this image path has already been indexed
            if image_path in already_indexed_image_paths:
                skipped_count += 1
                continue

            embeddings = embedder.get_embeddings(image_path)
            if embeddings:
                processed_count += 1
                for i, embedding in enumerate(embeddings):
                    new_embeddings.append(embedding)
                    # Store a tuple of (image_path, face_index)
                    new_image_paths.append((image_path, i))

    click.echo(f"\nProcessed {processed_count} new images, skipped {skipped_count} already indexed images.")

    if not new_embeddings:
        click.echo("No new faces found to index.")
        return

    indexer.add_embeddings(np.array(new_embeddings), new_image_paths)
    indexer.save()
    click.echo(f"Indexing complete. Total {len(indexer.index_map)} faces indexed.")

@cli.command()
@click.argument('image_path', type=click.Path(exists=True))
@click.option('--threshold', type=float, default=config.DEFAULT_SEARCH_THRESHOLD, help='Maximum distance for matching faces (lower is better).')
def search(image_path, threshold):
    """Searches for a face from the given image in the index."""
    click.echo(f"Searching for faces from {image_path} with a maximum distance of {threshold}...")
    
    # In the CLI, we still assume the query image has one clear face
    query_embeddings = embedder.get_embeddings(image_path)
    
    if not query_embeddings:
        click.echo("Could not detect a face in the query image.")
        return

    # Use the first detected face for searching
    query_embedding = query_embeddings[0]

    start_time = time.time()
    results = indexer.search(query_embedding, threshold)
    end_time = time.time()

    click.echo(f"Search completed in {end_time - start_time:.4f} seconds.")

    if results:
        click.echo("Found matches:")
        # results is now a list of tuples: ((image_path, face_index), similarity_score)
        for (path, face_index), score in results:
            click.echo(f"- Image: {path}, Face Index: {face_index}, Distance: {score:.4f} (Lower is better)")
    else:
        click.echo("No matches found.")

if __name__ == "__main__":
    cli()
