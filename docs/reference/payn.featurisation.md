## Featurization (`payn.Featurisation.Featurisation`)

Orchestrates the transformation of raw chemical identifiers (SMILES) into machine-readable numerical vectors. It supports a hybrid approach, allowing the generation of new fingerprints (ECFP, MFF) alongside the ingestion of pre-calculated molecular descriptors (e.g., DFT properties).

* **Bit Condensation:** Implements a `condensed_bits` function that automatically identifies and removes bit positions with zero variance across the dataset, reducing feature sparsity and dimensionality without information loss.
* **Deterministic Featurization:** The explicit transform pipeline ensures that feature vectors are generated identically for every run given the same configuration.
* **Binary Classification:** The pipeline includes a binary classification wrapper (`classify_binary`) that strictly maps continuous regression targets (e.g., yield %) to binary labels (Negative/Positive) based on a fixed threshold.

### Multi-Feature Fingerprinting (MFF) Reimplementation (`payn.Featurisation.MFFFingerprinter`)

Reimplementation of the feature generation strategy from *EasyChemML*, designed to maximize information capture by stacking diverse cheminformatics descriptors. 

The MFF vector is a concatenation of the following molecular representations, computed using RDKit:

* **Connectivity:** RDKit Fingerprints (branched and linear paths, lengths 2, 4, 6, 8).
* **Circular:** Morgan/ECFP fingerprints (radii 0, 2, 4, 6), computed both with standard invariants and feature-based invariants (FCFP).
* **Substructure:** Layered Fingerprints (max paths 2, 4, 6, 8) and MACCS Keys (167 bits).
* **Topology:** Avalon, Atom Pairs, and Topological Torsion descriptors.

The final vector length is dynamic, determined by the base `bit_length` parameter (default 2048) multiplied by the 22 variable-length components, plus the fixed-length MACCS keys. A local caching mechanism (`_fingerprint_cache`) ensures that identical SMILES strings within a dataset yield identical vectors without redundant computation. Missing data (flagged via `absence_flag`) is deterministically mapped to a zero-vector of the exact expected length, preserving matrix shape integrity.

::: payn.Featurisation.featurisation.Featurisation
