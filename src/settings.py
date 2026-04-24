from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_FILE = ROOT_DIR / "SPX_Data.xlsx"
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

REQUIRED_DIRS = [
    DATA_DIR,
    OUTPUT_DIR,
    FIGURE_DIR,
    TABLE_DIR,
]
