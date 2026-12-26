@echo off
rem The generic tracker. Give it a settings file, or none to start empty.
"%~dp0.venv\Scripts\python.exe" -X utf8 -m tracker %*
