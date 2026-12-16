"""The new opt-in modes have separate fingerprints and cannot silently alter an old run."""
import pytest
from reham_robolab import config

BASE = config.MODES["full"][1] + ("F7", "F8", "F9")


def test_wrist_features_are_independent_of_all_presets_and_hashes():
    for mode in config.MODES:
        config.configure(mode)
        assert not config.wrist_mode() and "wrist_load" not in config.params()
    config.configure("v9", BASE)
    assert config.params_hash().startswith("698630da")
    hashes = {config.params_hash()}
    for flags, want in [(("observe_wrist_load",), "observe"), (("persistent_wrist_load",), "P"),
                        (("adaptive_wrist_load",), "R"), (("WP", "WR"), "PR")]:
        config.configure("v9", BASE + flags)
        assert config.wrist_mode() == config.params()["wrist_load"]["mode"] == want
        assert config.params_hash() not in hashes
        hashes.add(config.params_hash())


@pytest.mark.parametrize("invalid", ["WO", "WP,F7", "WR,F9", "WP,F7,F9,WO", "WR,F7,F9,WO"])
def test_wrist_requires_guards_and_exclusive_observation(invalid):
    with pytest.raises(ValueError):
        config.resolve_cli(features=invalid)
    assert config.version() == "v8"
