"""
Unit tests for the payn.ConfigLoader.configArgParser module.

Focus:
1. Dynamic CLI Generation: Ensure nested config keys become flat CLI flags.
2. Argument Reconstruction: Verify flat flags are mapped back to nested dicts correctly.
3. Type Inference: Ensure CLI strings ('true', '1') become correct Python types.
4. Special Logic: Verify the '--experiment' shortcut for SLURM jobs.
"""

import pytest
import yaml
import json
import argparse
import os
from unittest.mock import MagicMock, patch
from typing import Dict, Any

from payn.ConfigLoader.configArgParser import ConfigArgParser


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def complex_config() -> Dict[str, Any]:
    """
    Returns a config with:
    1. Nested sections (general.verbose)
    2. Overlapping prefixes (spy vs spy_model) to test greedy matching.
    3. Various types (int, float, bool, list).
    """
    return {
        "general": {
            "verbose": 0,
            "user": "default_user",
            "experiment_id": "000"
        },
        # Case A: Prefix "spy"
        "spy": {
            "mode": "test"
        },
        # Case B: Prefix "spy_model" (Superstring of A)
        "spy_model": {
            "learning_rate": 0.01,
            "depth": 6,
            "use_gpu": False
        },
        "lists": {
            "items": [1, 2, 3]
        }
    }


@pytest.fixture
def config_file(tmp_path, complex_config) -> str:
    """Writes the complex config to a YAML file and returns path."""
    path = tmp_path / "config.yaml"
    with open(path, "w") as f:
        yaml.dump(complex_config, f)
    return str(path)


@pytest.fixture
def parser(config_file) -> ConfigArgParser:
    """Returns an initialized ConfigArgParser."""
    return ConfigArgParser(config_path=config_file)


# =============================================================================
# Tests: Initialization & Loading
# =============================================================================

def test_load_yaml(config_file) -> None:
    """Test loading a standard YAML file."""
    parser = ConfigArgParser(config_file)
    assert parser.config["general"]["verbose"] == 0


def test_load_json(tmp_path, complex_config) -> None:
    """Test loading a standard JSON file."""
    path = tmp_path / "config.json"
    with open(path, "w") as f:
        json.dump(complex_config, f)

    parser = ConfigArgParser(str(path))
    assert parser.config["general"]["user"] == "default_user"


def test_invalid_file_handling() -> None:
    """Test proper errors for missing or invalid files."""
    with pytest.raises(FileNotFoundError):
        ConfigArgParser("ghost.yaml")

    # Test unsupported extension
    with pytest.raises(ValueError, match="Unsupported config format"):
        ConfigArgParser("config.txt")


# =============================================================================
# Tests: Argument Generation (Flattening)
# =============================================================================

def test_arguments_exist(parser) -> None:
    """Test that flattened arguments are added to argparse."""
    # We can check the internal _actions list of argparse
    flags = [action.option_strings[0] for action in parser.parser._actions if action.option_strings]

    assert "--general_verbose" in flags
    assert "--spy_model_learning_rate" in flags
    assert "--lists_items" in flags
    assert "--experiment" in flags  # Special flag


# =============================================================================
# Tests: Overriding Logic (The Core)
# =============================================================================

def test_override_simple_value(parser) -> None:
    """Test overriding a simple integer nested value."""
    # Simulate CLI args: python run.py --general_verbose 5
    args = parser.parser.parse_args(["--general_verbose", "5"])

    new_config = parser.override_config(args)
    assert new_config["general"]["verbose"] == 5


def test_override_greedy_matching(parser) -> None:
    """
    CRITICAL: Test handling of underscores in section names.
    Config has 'spy' and 'spy_model'.
    Flag: --spy_model_depth 10

    Logic check:
    If greedy matching works, it maps to config['spy_model']['depth'].
    If it fails (lazy matching), it might try config['spy']['model_depth'] and fail.
    """
    args = parser.parser.parse_args(["--spy_model_depth", "10"])

    new_config = parser.override_config(args)
    assert new_config["spy_model"]["depth"] == 10
    # Ensure it didn't touch 'spy' section
    assert "model_depth" not in new_config["spy"]


def test_override_boolean_types(parser) -> None:
    """Test flexible boolean parsing (true/True/1)."""
    # 1. Test "True" string
    args_true = parser.parser.parse_args(["--spy_model_use_gpu", "True"])
    cfg_true = parser.override_config(args_true)
    assert cfg_true["spy_model"]["use_gpu"] is True

    # 2. Test "0" (False)
    args_false = parser.parser.parse_args(["--spy_model_use_gpu", "0"])
    cfg_false = parser.override_config(args_false)
    assert cfg_false["spy_model"]["use_gpu"] is False


def test_override_list(parser) -> None:
    """Test overriding a list argument."""
    # Lists use nargs='+', so pass multiple args
    args = parser.parser.parse_args(["--lists_items", "10", "20"])

    new_config = parser.override_config(args)
    assert new_config["lists"]["items"] == [10, 20]


# =============================================================================
# Tests: Special Features (--experiment)
# =============================================================================

def test_experiment_flag_shortcut(parser) -> None:
    """
    Test the --experiment USER-ID shortcut.
    Should override general.user and general.experiment_id.
    """
    args = parser.parser.parse_args(["--experiment", "JDOE-TEST01"])

    new_config = parser.override_config(args)

    assert new_config["general"]["user"] == "JDOE"
    assert new_config["general"]["experiment_id"] == "TEST01"


def test_experiment_flag_invalid_format(parser, capsys) -> None:
    """Test valid handling of malformed experiment strings."""
    # Missing hyphen
    args = parser.parser.parse_args(["--experiment", "INVALID_FORMAT"])

    parser.override_config(args)

    # Should print a warning (captured via capsys) and NOT crash/change config
    captured = capsys.readouterr()
    assert "format invalid" in captured.out
    assert parser.config["general"]["user"] == "default_user"  # Unchanged


# =============================================================================
# Tests: Error Handling
# =============================================================================

def test_override_unknown_key(parser) -> None:
    """
    Test fallback behavior if a flag is parsed but key reconstruction fails.

    Note: Argparse typically rejects unknown flags before override_config is called.
    To test override_config's error handling, we must manually inject an invalid arg
    into the namespace that mimics a flattened key that doesn't map back.
    """
    # Create a dummy namespace with a key that looks valid but matches nothing
    dummy_args = argparse.Namespace(ghost_section_key="val")

    # vars(dummy_args) -> {'ghost_section_key': 'val'}
    # _split_cli_key will likely return ['ghost_section_key'] (no prefix match)
    # _set_nested_config_value will look for 'ghost_section_key' in root, fail.

    # The code raises KeyError
    with pytest.raises(KeyError, match="CLI override failed"):
        parser.override_config(dummy_args)