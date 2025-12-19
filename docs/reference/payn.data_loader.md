## Data Loader (`payn.DataLoader.DataLoader`)

Provides a unified abstraction layer for data ingestion. It decouples the downstream pipeline from specific file formats, automatically inferring the correct parsing strategy (CSV vs. Excel) based on file extensions.

* **Dynamic:** The class accepts dynamic keyword arguments (`**kwargs`), allowing users to pass format-specific parameters (such as `sheet_name` for Excel or `delimiter` for CSV) directly from the central configuration file without requiring code changes.
::: payn.DataLoader.DataLoader