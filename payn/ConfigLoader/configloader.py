import pandas as pd
import os
import yaml
import json
from typing import Any, Dict

class ConfigLoader:
    """
    Handles the loading of YAML or JSON configuration files.

    Attributes:
        config_path (str): Path to the configuration file.
        file_type (str): Detected file type ('yaml' or 'json').
    """
    def __init__(self, config_path: str):
        """
        Initialize the ConfigLoader class.

        Args:
            config_path (str): Path to the input file.

        Raises:
            ValueError: If the file extension is not supported (.yaml, .yml, .json).
        """

        self.config_path = config_path
        self.file_type = self._infer_file_type()

    def _infer_file_type(self) -> str:
        """
        Infer file type based on the file extension.

        Returns:
            str: File type ('yaml' or 'json').

        Raises:
            ValueError: If the file extension is unsupported.
        """
        _, ext = os.path.splitext(self.config_path)
        ext = ext.lower()

        if ext in ['.yaml', '.yml']:
            return 'yaml'
        elif ext == '.json':
            return 'json'
        else:
            raise ValueError(f"Unsupported file extension: {ext}")

    def load_config(self) -> dict[str, Any]:
        """
        Load configuration from the specified file type.

        Returns:
            Dict[str, Any]: A Dictionary containing the configuration data.
        """
        if self.file_type == 'yaml':
            return self._load_yaml()
        elif self.file_type == 'json':
            return self._load_json()
        else:
            raise ValueError(f"Unsupported file type: {self.file_type}")

    def _load_yaml(self) -> Dict[str, Any]:
        """
        Load configuration from a YAML file.

        Returns:
            Dict[str, Any]: A Dictionary containing the configuration data.

        Raises:
            FileNotFoundError: If the YAML file cannot be found.
            yaml.YAMLError: If the YAML file contains syntax errors.

        """
        try:
            with open(self.config_path, 'r') as file:
                return yaml.safe_load(file)
        except FileNotFoundError as e:
            raise FileNotFoundError(f"YAML file not found: {self.config_path}") from e
        except yaml.YAMLError as e:
            raise ValueError(f"Error parsing YAML file: {e}") from e

    def _load_json(self) -> Dict[str, Any]:
        """
        Load raw configuration from a JSON file.

        Returns:
            Dict[str, Any]: The parsed JSON data.
        Raises:
            FileNotFoundError: If the JSON file cannot be found.
            ValueError: If the JSON file contains syntax errors.
        """
        try:
            with open(self.config_path, 'r') as file:
                return json.load(file)
        except FileNotFoundError as e:
            raise FileNotFoundError(f"JSON file not found: {self.config_path}") from e
        except json.JSONDecodeError as e:
            raise ValueError(f"Error parsing JSON file: {e}") from e

    def get(self, section: str, key: str, default: Any = None) -> Any:
        """
        Retrieve a specific configuration value.

        Args:
            section (str): The top-level section in the configuration (e.g., 'dataset').
            key (str): The specific key within that section.
            default (Any, optional): Value to return if the key is missing. Defaults to None.

        Returns:
            Any: The value associated with the specified section and key, or the default.
        """
        config = self.load_config()
        return config.get(section, {}).get(key, default)

    def get_all(self) -> Dict[str, Any]:
        """
        Retrieve the entire configuration data.

        Returns:
            Dict[str, Any]: A dictionary with all configuration data.
        """
        return self.load_config()

