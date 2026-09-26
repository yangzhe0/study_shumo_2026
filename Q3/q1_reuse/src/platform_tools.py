"""Find media executables without assuming Windows or a fixed installation."""
from pathlib import Path
import os, shutil, sys

ROOT = Path(__file__).resolve().parents[1]


def model_dir(name):
    """One project-level model store, shared by Q1/Q2/Q3."""
    base = Path(os.environ.get('MODELING_WEIGHTS', ROOT.parent / 'weights'))
    path = (base / name).resolve()
    if not path.is_dir():
        raise FileNotFoundError(f'Missing shared model directory: {path}; see project AGENTS.md')
    return path


def configure_media_path():
    # MMSA-FET also launches ffmpeg/ffprobe by name. Use the active environment
    # for these subprocesses as well as our explicit media_tool calls.
    directory = str(Path(sys.executable).resolve().parent)
    os.environ['PATH'] = directory + os.pathsep + os.environ.get('PATH', '')


configure_media_path()
def media_tool(name):
    override = os.environ.get('Q1_' + name.upper())
    if override:
        return Path(override)
    located = shutil.which(name)
    if not located:
        raise FileNotFoundError(f'Install {name} or set Q1_{name.upper()}')
    return Path(located)
