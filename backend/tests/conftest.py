"""
Test isolation. Runs before any `app` import:

- Chroma + uploads go to a throwaway directory, so tests never write vectors or
  fixture files into the real data/ folder (which the server rehydrates from).
- The LLM provider is forced to the offline extractive fallback, so tests are
  deterministic and never spend API credits. Set INTELLIDOC_TEST_LIVE_LLM=1 to
  use the providers configured in .env instead.
"""
import os
import shutil
import tempfile

_TEST_DATA_DIR = tempfile.mkdtemp(prefix="intellidoc-tests-")
os.environ["CHROMA_PERSIST_DIR"] = os.path.join(_TEST_DATA_DIR, "chroma")
os.environ["UPLOAD_DIR"] = os.path.join(_TEST_DATA_DIR, "uploads")
os.environ.setdefault("AUTO_LOAD_SAMPLE_DATASET", "false")
os.environ.setdefault("DEBUG_MODE", "false")
if os.environ.get("INTELLIDOC_TEST_LIVE_LLM") != "1":
    os.environ["LLM_PROVIDER"] = "fallback"


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_TEST_DATA_DIR, ignore_errors=True)
