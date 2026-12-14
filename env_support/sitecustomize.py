"""Prefer installed Windows MSVC runtimes over old base-Anaconda copies.

This file is local to F:/NLP/.venv. It does not change the system or base Python.
PyTorch 2.9.1 failed with c10.dll WinError 1114 until these were preloaded.
"""
import ctypes
import os
from pathlib import Path

_nlp_runtime_handles = []
if os.name == 'nt':
    _nlp_system32 = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32'
    for _nlp_name in (
        'vcruntime140.dll', 'vcruntime140_1.dll',
        'msvcp140.dll', 'msvcp140_1.dll', 'msvcp140_2.dll',
    ):
        _nlp_runtime = _nlp_system32 / _nlp_name
        if _nlp_runtime.is_file():
            _nlp_runtime_handles.append(ctypes.WinDLL(str(_nlp_runtime)))

# Keep plotting cache inside the project rather than the user profile.
import sys
os.environ.setdefault('MPLCONFIGDIR', str(Path(sys.prefix).parent / '.cache' / 'matplotlib'))
