from contextlib import contextmanager
import sys
import os
from typing import Generator

@contextmanager
def suppress_stdout()-> Generator[None, None, None]:
    """
    A context manager to suppress output to stdout.

    This is useful for silencing libraries that print excessively to the console
    during execution (e.g., verbose model training).

    Yields:
        None: Control is yielded back to the caller with stdout redirected to devnull.
    """
    with open(os.devnull, 'w') as fnull:
        old_stdout = sys.stdout
        sys.stdout = fnull
        try:
            yield
        finally:
            sys.stdout = old_stdout

@contextmanager
def suppress_output()-> Generator[None, None, None]:
    """
    A context manager to suppress output to both stdout and stderr.

    Yields:
        None: Control is yielded back to the caller with stdout and stderr redirected.
    """
    with open(os.devnull, 'w') as fnull:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = fnull
        sys.stderr = fnull
        try:
            yield
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
