"""
Unit tests for the payn.DataLoader module.

Tests file type inference, data loading integrity (CSV/Excel),
keyword argument propagation (e.g., sheet_name), and error handling.
"""

import pytest
import pandas as pd
from unittest.mock import patch, MagicMock
from typing import Generator, Dict

from payn.DataLoader.dataloader import DataLoader

# =============================================================================
# Test Data & Fixtures
# =============================================================================

SAMPLE_DATA = {
    "Column1": ["Row1", "Row2", "Row3"],
    "Column2": [1, 2, 3]
}


@pytest.fixture
def sample_files(tmp_path) -> Generator[Dict[str, str], None, None]:
    """
    Fixture creating actual temporary files to test real I/O operations.

    Yields:
        Dict with paths to 'excel', 'csv', 'csv_semicolon', and 'unsupported'.
    """
    excel_path = tmp_path / "test_data.xlsx"
    csv_path = tmp_path / "test_data.csv"
    csv_semi_path = tmp_path / "test_semi.csv"  # For testing kwargs (sep=';')
    unsupported_path = tmp_path / "data.unsupported"

    df = pd.DataFrame(SAMPLE_DATA)

    # 1. Standard Write
    df.to_excel(excel_path, index=False)
    df.to_csv(csv_path, index=False)

    # 2. Kwargs Write (Semicolon separator)
    df.to_csv(csv_semi_path, sep=";", index=False)

    # 3. Touch unsupported
    unsupported_path.touch()

    yield {
        "excel": str(excel_path),
        "csv": str(csv_path),
        "csv_semi": str(csv_semi_path),
        "unsupported": str(unsupported_path)
    }


# =============================================================================
# Tests: Initialization & Inference
# =============================================================================

def test_infer_file_type_extensions(sample_files: Dict[str, str]) -> None:
    """Test that file extensions (.csv, .xlsx) correctly map to internal types."""
    assert DataLoader(sample_files["excel"]).file_type == "excel"
    assert DataLoader(sample_files["csv"]).file_type == "csv"


def test_init_raises_invalid_extension(sample_files: Dict[str, str]) -> None:
    """Test strict rejection of unsupported extensions."""
    with pytest.raises(ValueError, match="Unsupported file extension"):
        DataLoader(sample_files["unsupported"])


# =============================================================================
# Tests: Data Loading (Integration)
# =============================================================================

def test_load_excel_standard(sample_files: Dict[str, str]) -> None:
    """Test standard Excel loading."""
    loader = DataLoader(sample_files["excel"])
    df = loader.load_data()
    pd.testing.assert_frame_equal(df, pd.DataFrame(SAMPLE_DATA))


def test_load_csv_standard(sample_files: Dict[str, str]) -> None:
    """Test standard CSV loading."""
    loader = DataLoader(sample_files["csv"])
    df = loader.load_data()
    pd.testing.assert_frame_equal(df, pd.DataFrame(SAMPLE_DATA))


def test_load_data_propagates_kwargs(sample_files: Dict[str, str]) -> None:
    """
    Test that **kwargs (e.g., sep=';') are correctly passed to pandas.

    This is crucial for handling non-standard CSVs or specific Excel sheets.
    """
    # Try loading the semicolon CSV without specifying sep (Should fail or parse wrong)
    loader_bad = DataLoader(sample_files["csv_semi"])
    df_bad = loader_bad.load_data()
    # It will likely load as 1 column if sep is wrong
    assert df_bad.shape[1] != 2

    # Now load with correct kwarg
    loader_good = DataLoader(sample_files["csv_semi"], sep=";")
    df_good = loader_good.load_data()
    pd.testing.assert_frame_equal(df_good, pd.DataFrame(SAMPLE_DATA))


# =============================================================================
# Tests: Mocking & Edge Cases
# =============================================================================

def test_load_excel_sheet_kwarg_mock() -> None:
    """
    Verify arguments passed to pandas via Mocking.

    This ensures that if we pass `sheet_name='Sheet2'`, pandas actually receives it.
    We don't need a real file for this, just verification of the call signature.
    """
    with patch("pandas.read_excel") as mock_read:
        mock_read.return_value = pd.DataFrame(SAMPLE_DATA)

        # Init with kwargs
        loader = DataLoader("dummy.xlsx", sheet_name="TargetSheet", header=None)
        loader.load_data()

        # Assert called with exactly these arguments
        mock_read.assert_called_once_with("dummy.xlsx", sheet_name="TargetSheet", header=None)


def test_missing_file_error() -> None:
    """Test that FileNotFoundError from pandas is propagated."""
    # We rely on pandas raising the error, so we expect it here
    loader = DataLoader("ghost_file.csv")
    with pytest.raises(FileNotFoundError):
        loader.load_data()


def test_internal_state_corruption() -> None:
    """
    Test the 'impossible' branch where file_type is invalid.

    This covers the `else: raise ValueError` block in `load_data`
    ensuring 100% coverage even for defensive coding.
    """
    loader = DataLoader("dummy.csv")
    # Manually corrupt the state
    loader.file_type = "corrupted_type"

    with pytest.raises(ValueError, match="Unsupported file type"):
        loader.load_data()