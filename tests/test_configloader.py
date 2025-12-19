"""
Unit tests for the payn.ConfigLoader module.

Tests the loading of YAML/JSON configurations, error handling for invalid files,
and the retrieval logic of the ConfigLoader class.
"""

import json
import pytest
import yaml
from unittest.mock import MagicMock, mock_open, patch
from typing import Generator, Any

from payn.ConfigLoader.configloader import ConfigLoader

# =============================================================================
# Test Data & Fixtures
# =============================================================================

YAML_CONTENT = """
general:
  user: "FBS"
  experiment_id: "000_dev"
featurisation:
  method: "ECFP"
  ECFP_bit_length: 2048
"""

JSON_CONTENT = json.dumps({
    "general": {
        "user": "FBS",
        "experiment_id": "000_dev"
    },
    "featurisation": {
        "method": "ECFP",
        "ECFP_bit_length": 2048
    }
})

@pytest.fixture
def mock_yaml_file() -> Generator[MagicMock, None, None]:
    """Fixture simulating a valid YAML file on disk."""
    with patch("builtins.open", mock_open(read_data=YAML_CONTENT)) as mock_file:
        yield mock_file

@pytest.fixture
def mock_json_file() -> Generator[MagicMock, None, None]:
    """Fixture simulating a valid JSON file on disk."""
    with patch("builtins.open", mock_open(read_data=JSON_CONTENT)) as mock_file:
        yield mock_file

# =============================================================================
# Tests: Initialization & File Type Inference
# =============================================================================

@pytest.mark.parametrize("filename, expected_type", [
    ("config.yaml", "yaml"),
    ("settings.yml", "yaml"),
    ("data.json", "json"),
    ("PATH/TO/config.yaml", "yaml")
])
def test_infer_file_type_success(filename: str, expected_type: str) -> None:
    """Test that file types are correctly inferred from various extensions."""
    loader = ConfigLoader(filename)
    assert loader.file_type == expected_type

def test_infer_file_type_unsupported() -> None:
    """Test that unsupported extensions raise ValueError."""
    with pytest.raises(ValueError, match="Unsupported file extension"):
        ConfigLoader("config.txt")

# =============================================================================
# Tests: Loading Logic (Success)
# =============================================================================

def test_load_yaml_success(mock_yaml_file: MagicMock) -> None:
    """Test loading a standard YAML file."""
    loader = ConfigLoader("config.yaml")
    config = loader.load_config()

    assert config["general"]["user"] == "FBS"
    assert config["featurisation"]["method"] == "ECFP"
    # Verify open was called correctly
    mock_yaml_file.assert_called_with("config.yaml", "r")

def test_load_json_success(mock_json_file: MagicMock) -> None:
    """Test loading a standard JSON file."""
    loader = ConfigLoader("config.json")
    config = loader.load_config()

    assert config["general"]["experiment_id"] == "000_dev"
    assert config["featurisation"]["ECFP_bit_length"] == 2048

# =============================================================================
# Tests: Error Handling (I/O and Syntax)
# =============================================================================

def test_file_not_found() -> None:
    """Test that FileNotFoundError is propagated correctly."""
    with patch("builtins.open", side_effect=FileNotFoundError):
        loader = ConfigLoader("missing.yaml")
        with pytest.raises(FileNotFoundError, match="YAML file not found"):
            loader.load_config()

def test_invalid_yaml_syntax() -> None:
    """Test that broken YAML syntax raises a ValueError."""
    bad_yaml = "key: value: [unbalanced"
    with patch("builtins.open", mock_open(read_data=bad_yaml)):
        loader = ConfigLoader("config.yaml")
        with pytest.raises(ValueError, match="Error parsing YAML"):
            loader.load_config()

def test_invalid_json_syntax() -> None:
    """Test that broken JSON syntax raises a ValueError."""
    bad_json = "{'key': 'value'" # Missing closing brace
    with patch("builtins.open", mock_open(read_data=bad_json)):
        loader = ConfigLoader("config.json")
        with pytest.raises(ValueError, match="Error parsing JSON"):
            loader.load_config()

# =============================================================================
# Tests: Value Retrieval (Getters)
# =============================================================================

def test_get_existing_value(mock_yaml_file: MagicMock) -> None:
    """Test retrieving a known value matches the source."""
    loader = ConfigLoader("config.yaml")
    # Note: No need to call load_config() manually; get() handles it.
    val = loader.get("general", "user")
    assert val == "FBS"

def test_get_missing_section(mock_yaml_file: MagicMock) -> None:
    """Test retrieving a value from a non-existent section returns default."""
    loader = ConfigLoader("config.yaml")
    val = loader.get("non_existent_section", "key", default="fallback")
    assert val == "fallback"

def test_get_missing_key_in_section(mock_yaml_file: MagicMock) -> None:
    """Test retrieving a missing key from an existing section returns default."""
    loader = ConfigLoader("config.yaml")
    val = loader.get("general", "missing_key", default=42)
    assert val == 42

def test_get_all(mock_yaml_file: MagicMock) -> None:
    """Test retrieving the full configuration dictionary."""
    loader = ConfigLoader("config.yaml")
    full_config = loader.get_all()
    assert isinstance(full_config, dict)
    assert "general" in full_config
    assert "featurisation" in full_config