import argparse
import yaml
import json
import os
from typing import Any, Dict, List, Optional, Union


class ConfigArgParser:
    """
    Dynamically generates an argparse CLI based on a hierarchical YAML/JSON configuration.

    This class allows every parameter in the config file to be overridden via command-line flags.
    It flattens nested structures (e.g., `section.key` becomes `--section_key`) and handles
    type inference automatically.

    Attributes:
        config_path (str): Path to the source configuration file.
        config (Dict[str, Any]): The loaded configuration dictionary.
        parser (argparse.ArgumentParser): The generated argument parser.
    """
    def __init__(self, config_path: str) -> None:
        """
        Initialize the parser and generate arguments from the config file.

        Args:
            config_path (str): Path to the YAML or JSON config file.
        """
        self.config_path = config_path
        self.config = self._load_config(config_path)
        self.parser = argparse.ArgumentParser(
            description="Dynamically override PAYN configuration parameters via CLI."
        )

        # Special Case: SLURM/user-Experiment ID shortcut
        self.parser.add_argument(
            "--experiment",
            type=str,
            default=None,
            help="Experiment identifier in the format USER-EXPID (e.g., FBS-FA-056). Overrides general.user and general.experiment_id."
        )

        self._auto_generate_arguments()

    def _load_config(self, path: str) -> Dict[str, Any]:
        """
        Load configuration from a file.

        Args:
            path (str): Path to the file.

        Returns:
            Dict[str, Any]: Loaded configuration data.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file format is unsupported or invalid.
        """
        _, ext = os.path.splitext(path)
        ext = ext.lower()
        try:
            if ext in ['.yaml', '.yml']:
                with open(path, "r") as file:
                    return yaml.safe_load(file)
            elif ext == '.json':
                with open(path, "r") as file:
                    return json.load(file)
            else:
                raise ValueError(f"Unsupported config format: {ext}")
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Configuration file not found: {path}") from e
        except (yaml.YAMLError, json.JSONDecodeError) as e:
            raise ValueError(f"Error parsing configuration file: {e}") from e

    def _auto_generate_arguments(self, prefix: str = "", d: Dict[str, Any] = None):
        """
        Recursively generates CLI arguments from the nested config dictionary.

        Args:
            prefix (str): The current namespace prefix (e.g., "dataset.").
            d (Dict[str, Any], optional): The current dictionary level. Defaults to root config.
        """
        if d is None:
            d = self.config

        for key, value in d.items():
            arg_name = f"{prefix}{key}" if prefix else key

            if isinstance(value, dict):
                # Recursive call for nested dictionaries
                self._auto_generate_arguments(prefix=f"{arg_name}.", d=value)
            else:
                # Flatten key for CLI flag: "dataset.path" -> "--dataset_path"
                arg_flag = "--" + arg_name.replace(".", "_")
                arg_type = self._infer_arg_type(value)

                if isinstance(value, bool):
                    # Handle boolean flags (allowing --flag/--no-flag logic)
                    self.parser.add_argument(
                        arg_flag, type=self._str2bool, nargs='?', const=True,
                        default=None, help=f"Override '{arg_name}' (bool, default: {value})"
                    )
                elif isinstance(value, list):
                    # Handle list arguments
                    elem_type = self._infer_arg_type(value[0]) if value else str
                    self.parser.add_argument(
                        arg_flag, type=elem_type, nargs='+',
                        default=None, help=f"Override '{arg_name}' (list, default: {value})"
                    )
                else:
                    # Handle standard single-value arguments
                    self.parser.add_argument(
                        arg_flag, type=arg_type,
                        default=None, help=f"Override '{arg_name}' (default: {value})"
                    )

    def _infer_arg_type(self, value: Any):
        """Infer the argparse type based on the value in the config."""
        if isinstance(value, bool):
            return self._str2bool
        elif isinstance(value, int):
            return int
        elif isinstance(value, float):
            return float
        else:
            return str

    def _str2bool(self, v: Any):
        """
        Convert CLI string input to a boolean.

        Args:
            v (Any): The input value.

        Returns:
            bool: The interpreted boolean value.

        Raises:
            argparse.ArgumentTypeError: If the value is not a valid boolean string.
        """
        if isinstance(v, bool):
            return v
        if v.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        elif v.lower() in ('no', 'false', 'f', 'n', '0'):
            return False
        else:
            raise argparse.ArgumentTypeError('Boolean value expected.')

    def parse_args(self) -> argparse.Namespace:
        """Parse the command-line arguments."""
        return self.parser.parse_args()

    def override_config(self, args: argparse.Namespace) -> Dict[str, Any]:
        """
        Apply CLI overrides to the configuration dictionary.

        Args:
            args (argparse.Namespace): The parsed CLI arguments.

        Returns:
            Dict[str, Any]: The updated configuration dictionary.

        Raises:
            KeyError: If a CLI argument cannot be mapped back to the config structure.
        """
        args_dict = vars(args)

        # Handle special case for --experiment
        experiment = args_dict.pop("experiment", None)
        if experiment:
            parts = experiment.split("-", 1)
            if len(parts) == 2:
                user, exp_id = parts
                self.config.setdefault("general", {})["user"] = user
                self.config["general"]["experiment_id"] = exp_id
                print(f"[Info] Parsed experiment name: user='{user}', experiment_id='{exp_id}'")
            else:
                print(f"[Warning] '--experiment' format invalid: '{experiment}' (expected format USER-EXPID)")

        for cli_key, cli_value in args_dict.items():
            if cli_value is not None:
                config_keys = self._split_cli_key(cli_key)
                success = self._set_nested_config_value(config_keys, cli_value)
                if not success:
                    raise KeyError(f"[Error] CLI override failed: config path '{'.'.join(config_keys)}' not found. Please check your flag names against the config structure.")

        return self.config

    def _set_nested_config_value(self, keys: list, value: Any) -> bool:
        """
        Recursively set a value in the nested configuration dictionary.

        Args:
            keys (List[str]): The list of keys representing the path (e.g., ['dataset', 'path']).
            value (Any): The value to set.

        Returns:
            bool: True if successful, False if the path was not found.
        """
        cfg = self.config
        # Traverse to the second-to-last key
        for i, key in enumerate(keys[:-1]):
            if key in cfg and isinstance(cfg[key], dict):
                cfg = cfg[key]
            else:
                # Fallback: Handle underscores in key names (e.g., 'meta_columns')
                # If 'meta_columns' was split into 'meta' and 'columns', try merging them.
                merged_key = "_".join(keys[:i+2])
                remaining_keys = keys[i+2:]
                if merged_key in self.config:
                    cfg = self.config[merged_key]
                    # Update keys list to match the merge and continue
                    # Note: This restart of traversal is a simplification;
                    # for deeper nesting with underscores, this logic might need recursion.
                    # Current implementation assumes single-level underscore issues at the top.
                    keys = [merged_key] + remaining_keys
                    break
                return False
        # Set the final key's value
        final_key = keys[-1]
        if final_key in cfg:
            cfg[final_key] = value
            return True
        return False

    def _split_cli_key(self, cli_key: str) -> list:
        """
        Split a flattened CLI key back into a nested list of keys.

        Uses greedy matching against top-level config sections to handle underscores correctly.
        (e.g., 'spy_model_metric' -> ['spy_model', 'metric'], not ['spy', 'model', 'metric']).

        Args:
            cli_key (str): The flattened key (e.g., "spy_model_eval_metric").

        Returns:
            List[str]: The reconstructed path (e.g., ["spy_model", "eval_metric"]).
        """
        # Sort keys by length (descending) to match the longest possible prefix first (Greedy Match)
        for section in sorted(self.config.keys(), key=len, reverse=True):
            prefix = section + "_"
            if cli_key.startswith(prefix):
                suffix = cli_key[len(prefix):]
                return [section, suffix]
        # If no prefix matches, assume it's a top-level key
        return [cli_key]

    def save_config(self, output_path: str = None):
        """
        Save the current configuration state to a file.

        Args:
            output_path (str, optional): Path to save the file. Defaults to original path.
        """
        output_path = output_path or self.config_path
        with open(output_path, "w") as file:
            if output_path.endswith(".json"):
                json.dump(self.config, file, indent=2)
            else:
                yaml.dump(self.config, file, sort_keys=False)