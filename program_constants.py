from pathlib import Path


TEXT_SCALE = 2
MAX_NEURONS = 1

RECORD_FRACTION = 0.09

##########################################################################
# I/O helpers
##########################################################################

ROOT = Path(__file__).resolve().parent
CSV_FILES = [
    ROOT / "data/unique_pairs_by_id_part1.csv",
    ROOT / "data/unique_pairs_by_id_part2.csv",
]

EXC_NTS = {}
INH_NTS = {}
NT_COLOR_MAP = {}

