"""
Unit tests for the payn.Featurisation module.

Focus:
1. Determinism (Feature concatenation order must be fixed).
2. Scientific Validity (Correct ECFP/MFF generation).
3. Data Integrity (Handling of NaNs, condensation of bits).
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock, patch
from payn.Featurisation.featurisation import Featurisation


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def mock_raw_data() -> pd.DataFrame:
    """Returns a simple DataFrame simulating raw loaded data."""
    return pd.DataFrame({
        'Aryl halide': ['CCO', 'c1ccccc1'],  # Ethanol, Benzene
        'Ligand': ['CCN', 'C'],  # Ethylamine, Methane
        'Existing_Feats': ['[1, 0]', '[0, 1]'],  # String representation of list
        'Yield': [10.5, 85.2]
    })


@pytest.fixture
def featuriser(mock_raw_data: pd.DataFrame) -> Featurisation:
    """
    Returns a Featurisation instance with mocked DataLoader.

    We patch 'payn.Featurisation.featurisation.DataLoader' so we don't
    need actual Excel files.
    """
    with patch('payn.Featurisation.featurisation.DataLoader') as MockLoader:
        # Configure the mock to return our fixture data
        mock_instance = MockLoader.return_value
        mock_instance.load_data.return_value = mock_raw_data.copy()

        feat = Featurisation(
            input_file_path="dummy_path.xlsx",
            sheet_name="Sheet1",
            columns=['Aryl halide', 'Ligand'],  # Order matters!
            method='ECFP',
            bit_length=16,  # Small length for easier debugging
            radius=2,
            condensed_bits=False,  # False to easily verify length
            combined_feature_column_name="Features"
        )
        return feat


# =============================================================================
# Tests: Initialization & Configuration
# =============================================================================

def test_initialization_structure(featuriser: Featurisation) -> None:
    """Test that the object initializes with correct attributes and loads data."""
    assert featuriser.columns == ['Aryl halide', 'Ligand']
    assert len(featuriser.raw_data) == 2
    assert featuriser.method == 'ECFP'


def test_from_config_factory() -> None:
    """Test the configuration-based constructor."""
    config = {
        "dataset": {
            "file_path": "dummy.xlsx",
            "sheet_name": "Sheet1",
            "input_columns": ["ColA"],
            "target_column": "Yield",
            "yield_limit": 100,
            "absence_flag": ["NaN"],
            "yield_classification_threshold": 0.5
        },
        "featurisation": {
            "method": "ECFP",
            "ECFP_bit_length": 1024,
            "ECFP_radius": 2,
            "condense_bits": True,
            "combined_features_column_name": "FP_All"
        },
        "meta_columns": {},
        "general": {"usage_mode": "training"}
    }

    with patch('payn.Featurisation.featurisation.DataLoader') as MockLoader:
        MockLoader.return_value.load_data.return_value = pd.DataFrame()
        feat = Featurisation.from_config(config)

        assert feat.bit_length == 1024
        assert feat.combined_features_column_name == "FP_All"


# =============================================================================
# Tests: Scientific Logic & Determinism (CRITICAL)
# =============================================================================

def test_feature_concatenation_order(featuriser: Featurisation) -> None:
    """
    Verify that features are concatenated in the EXACT order of 'columns'.

    This guards against the 'Set' bug where order becomes random.
    """
    # Create two columns with known simple inputs
    # We will verify that the final vector is len(A) + len(B)
    # and that the first half corresponds to A.

    df = featuriser.transform()

    # We used bit_length=16 and 2 columns.
    # Total length should be 16 + 16 = 32 (since condensed_bits=False in fixture)
    combined_vec = df.iloc[0]['Features']

    assert len(combined_vec) == 32

    # Verify the vector is constructed as [FP_Aryl_halide + FP_Ligand]
    # We check the individual columns which are also saved
    fp_aryl = df.iloc[0]['FP_Aryl halide']
    fp_ligand = df.iloc[0]['FP_Ligand']

    # Slice the combined vector
    part_1 = combined_vec[0:16]
    part_2 = combined_vec[16:32]

    assert part_1 == fp_aryl
    assert part_2 == fp_ligand
    # If the bug were present (reversed order), this would fail:
    if part_1 != part_2:  # Only check if they are actually different
        assert part_1 != fp_ligand


def test_determinism_across_runs(featuriser: Featurisation) -> None:
    """
    Scientific Integrity: Running transform twice produces bit-wise identical results.
    """
    df1 = featuriser.transform()
    df2 = featuriser.transform()

    vec1 = df1.iloc[0]['Features']
    vec2 = df2.iloc[0]['Features']

    assert vec1 == vec2


def test_condense_bits_logic(featuriser: Featurisation) -> None:
    """Test that invariant bits (all 0s or all 1s) are removed."""
    # Custom series:
    # Col 0: [0, 1] (Variance -> Keep)
    # Col 1: [0, 0] (Invariant 0 -> Drop)
    # Col 2: [1, 1] (Invariant 1 -> Drop)
    fingerprints = pd.Series([
        [0, 0, 1],
        [1, 0, 1]
    ])

    condensed = featuriser.condense_bits(fingerprints)

    # Result should only have the first column
    assert condensed.iloc[0] == [0]
    assert condensed.iloc[1] == [1]


# =============================================================================
# Tests: Method Implementation (ECFP / MFF / Existing)
# =============================================================================

def test_featurise_ecfp_validity(featuriser: Featurisation) -> None:
    """Test that ECFP generates valid bit vectors."""
    # 'C' (Methane) should have a very sparse fingerprint
    # 'c1ccccc1' (Benzene) should be populated
    df = featuriser.transform()

    benzene_fp = df.iloc[1]['FP_Aryl halide']  # Index 1 is Benzene
    assert sum(benzene_fp) > 0  # Should have some bits set
    assert all(x in [0, 1] for x in benzene_fp)  # Binary check


def test_featurise_mff_integration(featuriser: Featurisation) -> None:
    """Test the MFF method branch."""
    featuriser.method = 'MFF'

    # MFFFingerprinter is external, but we want to ensure the loop works
    # We will assume MFFFingerprinter works (tested elsewhere) or mock it.
    # Here we mock the internal call to avoid RDKit dependency issues in minimal envs
    # But for a real test, let's use the real class logic if available.

    with patch('payn.Featurisation.featurisation.MFFFingerprinter') as MockMFF:
        mock_instance = MockMFF.return_value
        # Mock featurise to return a dummy list of lists
        mock_instance.featurise.return_value = [[1, 0, 1], [0, 1, 0]]

        # We must set condensed_bits=False to match the mock output length easily
        featuriser.condensed_bits = False

        df = featuriser.transform()

        # Check that the MFF specific code path was executed
        assert 'FP_Aryl halide' in df.columns
        assert df.iloc[0]['FP_Aryl halide'] == [1, 0, 1]


def test_apply_existing_features(featuriser: Featurisation) -> None:
    """Test parsing of pre-existing feature columns (strings to lists)."""
    featuriser.existing_feature_columns = ['Existing_Feats']
    # We only process existing columns here
    featuriser.columns = []

    df = featuriser.transform()

    result = df.iloc[0]['FP_Existing_Feats']
    assert isinstance(result, list)
    assert result == [1, 0]  # Matches the fixture string '[1, 0]'


# =============================================================================
# Tests: Classification Helpers
# =============================================================================

def test_classify_binary(featuriser: Featurisation) -> None:
    """
    Test converting continuous yield to binary labels.
    Yields: [10.5, 85.2]
    Threshold: 0.2 (20%) -> Cutoff 20.0
    Expected: [0, 1]
    """
    # Setup necessary attributes usually handled by config
    featuriser.yield_limit = 100.0
    featuriser.classification_threshold = 0.2  # 20%
    featuriser.regression_column_name = 'Yield'
    featuriser.bin_column_name = 'target_bin'

    df = featuriser.classify_binary()

    assert 'target_bin' in df.columns
    assert df.iloc[0]['target_bin'] == 0  # 10.5 < 20
    assert df.iloc[1]['target_bin'] == 1  # 85.2 > 20


def test_invalid_method_error(featuriser: Featurisation) -> None:
    """Ensure invalid method strings raise ValueError."""
    featuriser.method = "MAGIC_WAND"
    with pytest.raises(ValueError, match="Invalid method"):
        featuriser.transform()