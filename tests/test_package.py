import casefile


def test_package_import_exposes_version() -> None:
    assert casefile.__version__ == "0.1.0"
