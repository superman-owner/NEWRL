"""Launch the isolated Apeiron MT5 execution agent on its Windows host."""

import os

import uvicorn


if __name__ == "__main__":
    uvicorn.run(
        "backend.mt5_agent:app",
        host=os.getenv("APEIRON_MT5_AGENT_HOST", "127.0.0.1"),
        port=int(os.getenv("APEIRON_MT5_AGENT_PORT", "8890")),
        log_level=os.getenv("APEIRON_LOG_LEVEL", "INFO").lower(),
    )
