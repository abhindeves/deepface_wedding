# core/face_embedder.py

import cv2
from deepface import DeepFace
import config
import pprint

class FaceEmbedder:
    def __init__(self):
        self.model_name = config.MODEL_NAME

    def get_embeddings(self, image_path):
        """
        Detects all faces in an image and returns a list of their embeddings.

        Args:
            image_path: Path to the image file.

        Returns:
            A list of face embeddings. Each item in the list is a numpy array.
            Returns an empty list if no faces are detected or if there's an error.
        """
        try:
            # DeepFace.represent returns a list of dictionaries, one for each detected face.
            embedding_objs = DeepFace.represent(
                img_path=image_path,
                model_name=self.model_name,
                enforce_detection=True  # Ensure at least one face is found
            )
            # Extract just the embedding vector from each dictionary
            embeddings = [obj["embedding"] for obj in embedding_objs]
            return embeddings
        except (ValueError, cv2.error) as e:
            # This can happen if no face is detected or other image issues
            print(f"Could not process image {image_path}: {e}")
            return []

if __name__ == "__main__":
    # Example usage & test harness
    test_images = [
        "C:\\Users\\ADMIN\\Dev\\kailas\\face-search-system\\data\\collection_images\\Abhin_1_front_face.jpg",       # Single face
        "C:\\Users\\ADMIN\\Dev\\kailas\\face-search-system\\data\\collection_images\\Achan_achama_amma.jpg", # Multiple faces
        "C:\\Users\\ADMIN\\Dev\\kailas\\face-search-system\\data\\collection_images\\No_Face_Image.jpg",        # No face
    ]

    embedder = FaceEmbedder()

    for img_path in test_images:
        print("=" * 80)
        print(f"Testing image: {img_path}")
        embeddings = embedder.get_embeddings(img_path)

        if not embeddings:
            print("No embeddings returned.")
        else:
            print(f"Found {len(embeddings)} embedding(s).")

            # Show structure of first embedding
            print("Sample embedding (first 10 values):")
            pprint.pprint(embeddings[0][:10])  # just show first 10 numbers for readability
            print(f"Embedding length: {len(embeddings[0])}")