"""Temp dirs that are removed when the test finishes (checkpoints are ~350 MB)."""
import shutil
import tempfile


def tmpdir(testcase):
    d = tempfile.mkdtemp()
    testcase.addCleanup(shutil.rmtree, d, True)
    return d
