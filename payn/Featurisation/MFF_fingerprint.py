from typing import List, Dict, Optional, Union
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, MACCSkeys
from rdkit.Avalon import pyAvalonTools
from tqdm import tqdm


class MFFFingerprinter:
    """
    Generates Multi-Feature Fingerprints (MFF) for a list of SMILES strings using RDKit.
    This is an updated reimplementation of the MFF fingerprinting method from EasyChemML by Dr. Marius Kühnemund.
    See: https://github.com/mkueh/EasyChemML/tree/main
    The fingerprint includes various types of cheminformatics descriptors such as
    RDKit, Morgan, Avalon, MACCS, AtomPair, and Torsion fingerprints.
    Attributes:
        bit_length (int): The bit length for variable-length sub-fingerprints.
        absence_flag (Optional[List[str]]): List of strings representing missing
            data (e.g., ["ND", "NaN"]). Rows matching this will return a zero-vector.
    """

    def __init__(self, bit_length: int, absence_flag: List[str] = None):
        """
        Initialize the MFFFingerprinter.

        Args:
            bit_length (int): The bit length for variable-length fingerprints (e.g., Morgan).
            absence_flag (List[str]): List of values in the input column that indicate missing
                data. These will be skipped and filled with zeros.
        """
        self.bit_length = bit_length
        self._fingerprint_cache: Dict[str, List[int]] = {}
        self.absence_flag = absence_flag

    def featurise(self, smiles_list: List[str]) -> List[List[int]]:
        """
        Compute MFF fingerprints for a list of SMILES strings.
        Utilizes a cache to avoid re-computing fingerprints for duplicate SMILES
        within the dataset.

        Args:
            smiles_list (List[str]): List of SMILES strings.

        Returns:
            List[List[int]]: List of flattened fingerprint vectors.
        """
        fingerprints = []
        for smi in tqdm(smiles_list, desc="Generating MFF fingerprints"):
            if smi in self._fingerprint_cache:
                fingerprints.append(self._fingerprint_cache[smi])
            else:
                fp = self._featurise_one(smi)
                self._fingerprint_cache[smi] = fp
                fingerprints.append(fp)
        return fingerprints

    def _featurise_one(self, smiles: str) -> List[int]:
        """
        Compute the MFF fingerprint for a single SMILES string.

        Concatenates the following descriptors:
        - RDKit (Branched & Linear paths: lengths 2, 4, 6, 8)
        - Morgan (Normal & Feature-based: radii 0, 2, 4, 6)
        - Layered (maxPaths 2, 4, 6, 8)
        - Avalon
        - MACCS Keys
        - Atom Pairs
        - Topological Torsion

        Args:
            smiles (str): A SMILES string.

        Returns:
            List[int]: Flattened fingerprint vector.

        Raises:
            ValueError: If the SMILES cannot be parsed into a molecule.
        """
        if self.absence_flag and smiles in self.absence_flag:
            return [0] * self._fingerprint_length()

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES string: {smiles}")

        fingerprint = []

        # RDKit fingerprints (branched paths)
        for max_path in [2, 4, 6, 8]:
            gen = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=max_path, fpSize=self.bit_length,
                                                             branchedPaths=True)
            fingerprint.extend(gen.GetFingerprintAsNumPy(mol).tolist())

        # RDKit fingerprints (linear paths)
        for max_path in [2, 4, 6, 8]:
            gen = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=max_path, fpSize=self.bit_length,
                                                             branchedPaths=False)
            fingerprint.extend(gen.GetFingerprintAsNumPy(mol).tolist())

        # Morgan fingerprints (normal)
        for radius in [0, 2, 4, 6]:
            gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=self.bit_length)
            fingerprint.extend(gen.GetFingerprintAsNumPy(mol).tolist())

        # Morgan fingerprints (with features)
        for radius in [0, 2, 4, 6]:
            gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=self.bit_length,
                                                            atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen())
            fingerprint.extend(gen.GetFingerprintAsNumPy(mol).tolist())

        # Layered fingerprints
        for max_path in [2, 4, 6, 8]:
            fp = Chem.LayeredFingerprint(mol, fpSize=self.bit_length, maxPath=max_path)
            arr = np.zeros((self.bit_length,), dtype=np.int8)
            DataStructs.ConvertToNumpyArray(fp, arr)
            fingerprint.extend(arr.tolist())

        # Avalon fingerprint
        avalon_fp = pyAvalonTools.GetAvalonFP(mol, nBits=self.bit_length)
        fingerprint.extend(list(avalon_fp))

        # MACCS keys (fixed length of 166 bits)
        maccs_fp = MACCSkeys.GenMACCSKeys(mol)
        fingerprint.extend(list(maccs_fp))

        # Atom pairs fingerprint
        atom_pair_gen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=self.bit_length)
        fingerprint.extend(atom_pair_gen.GetFingerprintAsNumPy(mol).tolist())

        # Topological torsion fingerprint
        topo_torsion_gen = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=self.bit_length)
        fingerprint.extend(topo_torsion_gen.GetFingerprintAsNumPy(mol).tolist())

        return fingerprint

    def _fingerprint_length(self) -> int:
        """
        Estimate the total length of a flattened fingerprint.

        Used to generate zero-vectors for missing data rows.

        Returns:
            int: Total length of all concatenated sub-fingerprints.
        """
        maccs_len = 166
        num_rdkit = 2 * 4   # branched & linear x path lengths
        num_morgan = 2 * 4  # plain + feature-based x radii
        num_layered = 4
        num_atom_fp = 1
        num_torsion_fp = 1
        num_avalon = 1

        total_components = (
            num_rdkit + num_morgan + num_layered +
            num_atom_fp + num_torsion_fp + num_avalon
        )
        return total_components * self.bit_length + maccs_len

