import sys
from pathlib import Path

# permite `from helpers.scenarios import ...` en los tests
sys.path.insert(0, str(Path(__file__).parent))
