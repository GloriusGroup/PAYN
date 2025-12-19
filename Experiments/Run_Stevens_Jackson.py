import pandas as pd
import os
from rdkit import Chem
from payn.ConfigLoader import ConfigLoader

'''
First part of this script was used to cleanse the Stevens_Jacksons Ni Borylation Dataset
Second part is PU Learning but using the DFT features instead of ECFP or a version with an out of sample test set
'''

os.chdir('../..')
def inchi_to_smiles(inchi: str) -> str:
    """
    Converts an InChI string to a SMILES string using RDKit.

    Parameters:
        inchi (str): The InChI representation of a molecule.

    Returns:
        str: The SMILES representation, or None if conversion fails.
    """
    try:
        mol = Chem.inchi.MolFromInchi(inchi)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, canonical=True)
    except:
        return None


def min_max_scale(series: pd.Series) -> pd.Series:
    min_val = series.min()
    max_val = series.max()
    if min_val == max_val:
        return pd.Series([0.0] * len(series), index=series.index)  # constant value column
    return (series - min_val) / (max_val - min_val)



def standard_scale(series: pd.Series) -> pd.Series:
    mean = series.mean()
    std = series.std()
    if std == 0:
        return pd.Series([0.0] * len(series), index=series.index)
    return (series - mean) / std


def scale_features(df: pd.DataFrame, method: str = "minmax") -> pd.DataFrame:
    scaled_df = df.copy()
    for col in scaled_df.columns:
        if method == "minmax":
            scaled_df[col] = min_max_scale(scaled_df[col])
        elif method == "zscore":
            scaled_df[col] = standard_scale(scaled_df[col])
        else:
            raise ValueError(f"Unknown method '{method}'")
    return scaled_df




#read Dataset
df_dft = pd.read_csv(r'C:\Users\Jan\PycharmProjects\PAYN\datasets\Stevens_Jackson_Ni_Borylation\data_EtOH_Final.csv')
df_dft_ext = pd.read_csv(r'C:\Users\Jan\PycharmProjects\PAYN\datasets\Stevens_Jackson_Ni_Borylation\external_ligand_data_EtOH.csv')

# Order columns
electrophile_inchi = df_dft['Electrophile_inchi'].tolist()
Ligand_inchi = df_dft['Ligand_inchi'].tolist()
yield_ = df_dft['Yield'].tolist()


#scale dft features
columns_to_drop = ['Electrophile', 'Electrophile_inchi', 'Ligand', 'Ligand_inchi', 'Product_inchi', 'Solvent_inchi', 'Yield']
df_dft.drop(columns=columns_to_drop, inplace=True)


#switch to smiles and round yield
Electrophile_smiles = [inchi_to_smiles(inchi) for inchi in electrophile_inchi]
Ligand_smiles = [inchi_to_smiles(inchi) for inchi in Ligand_inchi]
yield_rounded = [round(y, 2) for y in yield_]


def contract_dataframe(df: pd.DataFrame, column_name: str = "Features_combined") -> pd.DataFrame:
    return pd.DataFrame({column_name: df.values.tolist()})


#save mim max scaled
df_scaled = scale_features(df_dft, method="minmax")

df_contracted = contract_dataframe(df_scaled)
combined_df = pd.concat([pd.Series(Electrophile_smiles, name='Electrophile_smiles'), pd.Series(Ligand_smiles, name='Ligand_smiles'), pd.Series(yield_rounded, name='Yield'), df_contracted], axis=1)
combined_df.to_csv(r'C:\Users\Jan\PycharmProjects\PAYN\datasets\Stevens_Jackson_Ni_Borylation\data_EtOH_Smiles_min_max.csv', index=False)

#save Z scaled
df_scaled = scale_features(df_dft, method="zscore")
df_contracted = contract_dataframe(df_scaled)
combined_df = pd.concat([pd.Series(Electrophile_smiles, name='Electrophile_smiles'), pd.Series(Ligand_smiles, name='Ligand_smiles'), pd.Series(yield_rounded, name='Yield'), df_contracted], axis=1)
combined_df.to_csv(r'C:\Users\Jan\PycharmProjects\PAYN\datasets\Stevens_Jackson_Ni_Borylation\data_EtOH_Smiles_zscore.csv', index=False)
df_scaled = scale_features(df_dft, method="minmax")


print('done')