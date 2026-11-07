"""Keep pytest's tmp_path inside the worktree (work/pytest): /tmp is off limits on these boxes."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pytest_configure(config):
    if not config.option.basetemp:
        os.makedirs(os.path.join(ROOT, 'work'), exist_ok=True)
        config.option.basetemp = os.path.join(ROOT, 'work', 'pytest')
