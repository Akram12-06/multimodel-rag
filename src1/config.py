import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()


@dataclass
class Settings:
    chroma_experiment_dir: str = os.getenv("CHROMA_EXPERIMENT_DIR", "./chroma_db_experiment")
    wiki_json_path: str = os.getenv("WIKI_JSON_PATH", "./wikipedia_embeddings.json")
    media_assets_dir: str = os.getenv("MEDIA_ASSETS_DIR", "./media_assets")

    wiki_collection: str = os.getenv("WIKI_COLLECTION_EXPERIMENT", "wiki_text_exp")
    image_collection: str = os.getenv("IMAGE_COLLECTION_EXPERIMENT", "stock_images_exp")
    audio_collection: str = os.getenv("AUDIO_COLLECTION_EXPERIMENT", "esc50_audio_exp")


SETTINGS = Settings()
