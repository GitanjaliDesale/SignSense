from src import config


def test_paths_are_relative_to_repo_and_exist_as_dirs():
    assert config.ROOT_DIR.name  # derived, not hard-coded
    for p in (config.MODELS_DIR, config.RESULTS_DIR, config.DATASET_DIR):
        assert p.is_dir()
        assert config.ROOT_DIR in p.parents


def test_split_fractions_sum_to_one():
    assert abs(config.TRAIN_FRACTION + config.VAL_FRACTION + config.TEST_FRACTION - 1) < 1e-9


def test_app_name_and_models():
    assert config.APP_NAME == "SignSense"
    assert set(config.MODEL_KEYS) == set(config.MODEL_FILES) == set(config.MODEL_DISPLAY_NAMES)
    assert 0 < config.CONFIDENCE_THRESHOLD < 1
