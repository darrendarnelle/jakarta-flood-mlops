from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_preprocessing_script_exists():
    assert (ROOT_DIR / "src" / "preprocess.py").is_file()


def test_training_script_exists():
    assert (ROOT_DIR / "src" / "train.py").is_file()
