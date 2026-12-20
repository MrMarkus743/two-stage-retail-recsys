"""Production entry point for serving the trained recommender."""

import logging

from src.api.app import create_app
from src.pipeline.recommender import TwoStageRecommender

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def load_recommender() -> TwoStageRecommender:
    """Load the recommender and all required artifacts from default paths."""
    logger.info("Loading recommender artifacts...")
    recommender = TwoStageRecommender.from_artifacts()
    logger.info("Recommender initialized successfully.")
    return recommender


# Keep artifact loading out of app.py so unit tests can inject a fake recommender.
app = create_app(recommender=load_recommender())
