## Splitting of Dataset (`payn.Splitting.DataSplitting`)

Provides reproducible mechanisms for partitioning data into training, validation, and test sets. It prevents data leakage by ensuring total isolation of indices across splits.

The following splitting strategies are implemented:

* **Random Split (K-Fold/Single):** Standard stratified shuffling (with random seed from config) for general-purpose evaluation. 5-fold splitting is our default within this work.
* **Scaffold Split (Leave-One-Group-Out):** Partitions data based on molecular scaffolds (core structures). This evaluates the model's ability to generalize to structurally distinct families of molecules.
* **Butina Clustering Split:** Uses RDKit's Butina algorithm to cluster molecules based on Tanimoto similarity (using fingerprints). Entire clusters are assigned to either train or test sets to ensure that the test set is chemically distinct from the training set, enforcing a rigorous test of out-of-domain generalization. 

All splitting methods are tightly integrated with `payn.DataSchema` validators to automatically verify split integrity (conservation of row counts, mutual exclusivity of indices) before any training occurs.

::: payn.Splitting.splitting.DataSplitting
