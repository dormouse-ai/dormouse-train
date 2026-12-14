import sys
from pathlib import Path

# The sandbox package lives under sandbox/, next to the engine's src/; tests
# import it by name from any working directory.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
