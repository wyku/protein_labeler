"""
Configuration loading utilities
"""
import yaml
import os


def load_config(config_path=None):
    """Load configuration file"""
    if config_path is None:
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "configs", "default.yaml"
        )
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)
