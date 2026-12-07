@echo off
rem Double-click to crawl all meetings in a separate PowerShell window (independent of VS Code / Claude Code).
rem Safe to run again after stopping: already-downloaded meetings are skipped.
rem A second copy refuses to start while one is running.
start "Assembly minutes crawl" powershell.exe -NoExit -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_crawl.ps1" %*
