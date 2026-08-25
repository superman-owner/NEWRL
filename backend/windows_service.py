"""PyWin32 service wrapper for the single-writer MT5 execution agent."""

from __future__ import annotations

import os
import socket

import servicemanager
import uvicorn
import win32event
import win32service
import win32serviceutil


class ApeironMT5AgentService(win32serviceutil.ServiceFramework):
    _svc_name_ = "ApeironMT5Agent"
    _svc_display_name_ = "Apeiron MT5 Execution Agent"
    _svc_description_ = "Single-writer authenticated MetaTrader 5 execution service for Project Apeiron"

    def __init__(self, args):
        super().__init__(args)
        self.stop_event = win32event.CreateEvent(None, 0, 0, None)
        socket.setdefaulttimeout(30)
        self.server = uvicorn.Server(
            uvicorn.Config(
                "backend.mt5_agent:app",
                host=os.getenv("APEIRON_MT5_AGENT_HOST", "127.0.0.1"),
                port=int(os.getenv("APEIRON_MT5_AGENT_PORT", "8890")),
                log_level=os.getenv("APEIRON_LOG_LEVEL", "info").lower(),
            )
        )

    def SvcStop(self):
        self.ReportServiceStatus(win32service.SERVICE_STOP_PENDING)
        self.server.should_exit = True
        win32event.SetEvent(self.stop_event)

    def SvcDoRun(self):
        servicemanager.LogInfoMsg("Apeiron MT5 Execution Agent starting")
        self.server.run()


if __name__ == "__main__":
    win32serviceutil.HandleCommandLine(ApeironMT5AgentService)
