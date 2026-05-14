"""
conftest.py — pytest configuration for pointcloud_localizer tests.
Adds the project root to sys.path so imports work without installation.
"""
import sys
import pathlib

# Project root = parent of this file's directory (tests/)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
