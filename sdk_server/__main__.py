"""Start the rover bridge: python -m sdk_server [--port 8000].

Then open http://localhost:<port> and click Join (first start takes ~15 s while the browser connects).
"""

import argparse
import asyncio
import os


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.getenv("SDK_PORT", "8000")))
    args = parser.parse_args()
    # The bridge's own browser page connects back to this port
    os.environ["SDK_PORT"] = str(args.port)
    os.environ.setdefault("SDK_SELF_URL", f"http://127.0.0.1:{args.port}")

    from hypercorn.asyncio import serve
    from hypercorn.config import Config

    from .main import app

    config = Config()
    config.bind = [f"{args.host}:{args.port}"]
    asyncio.run(serve(app, config))


if __name__ == "__main__":
    main()
