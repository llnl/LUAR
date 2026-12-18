"""Start the local LUAR attribution API with fixed settings."""
import os
import sys
from pathlib import Path

import uvicorn


def main():
    if len(sys.argv) > 1:
        raise SystemExit("Run python main.py without arguments.")

    # Resolve weights, data and saved profiles from the repository root in any IDE.
    os.chdir(Path(__file__).resolve().parent)
    uvicorn.run(
        "attribution.api:create_app",
        factory=True,
        host="127.0.0.1",
        port=8000,
        workers=1,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
