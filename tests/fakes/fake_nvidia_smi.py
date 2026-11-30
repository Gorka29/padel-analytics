"""`nvidia-smi` simulado: una fila CSV por segundo hasta recibir SIGTERM (T-161)."""

import sys
import time
from datetime import datetime

if not any(x.startswith("--query-gpu=") for x in sys.argv) or "-l" not in sys.argv:
    sys.exit("fake nvidia-smi: se esperaba --query-gpu=... y -l 1")
while True:
    ts = datetime.now().strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]
    print(f"{ts}, 0, 1024, 24564, 37, 55, 120.50", flush=True)
    time.sleep(1.0)
