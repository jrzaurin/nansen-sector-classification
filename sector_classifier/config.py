from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
RESULTS_DIR = ROOT_DIR / "results"

SECTORS_YAML = DATA_DIR / "sectors.yaml"
GROUND_TRUTH_PQ = DATA_DIR / "ground_truth.pq"
FEW_SHOT_EXAMPLES_PATH = ARTIFACTS_DIR / "few_shot_examples.json"

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_N_WORKERS = 5
BATCH_SIZE = 5
MAX_ATTEMPTS = 3

# Fraction of the full dataset held out for testing
TEST_SIZE = 0.10

# Fraction of the training set used as few-shot examples
FEW_SHOT_FRACTION = 0.10
