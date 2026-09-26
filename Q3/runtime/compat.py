"""Read trusted NumPy-2 numeric pickles in the shared NumPy-1 MS runtime.

Only module names change; original feature bytes, dtypes and values stay intact.
This is not a safe unpickler for untrusted input.
"""
import importlib
import sys
import numpy as np

def configure():
    if np.lib.NumpyVersion(np.__version__) < '2.0.0':
        for name in ['numeric', 'multiarray', '_multiarray_umath']:
            sys.modules.setdefault('numpy._core.'+name, importlib.import_module('numpy.core.'+name))

configure()
