import sys
import pandas as pd
import numpy as np

from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import rdFingerprintGenerator

from chembl_webresource_client.new_client import new_client

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA

from qiskit import QuantumCircuit
from qiskit_aer import Aer

# =========================================
# Utility functions
# =========================================

def valid_smiles(smiles):
    return Chem.MolFromSmiles(smiles) is not None


def smiles_to_fp(smiles, n_bits=2048):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    return np.array(fgen.GetFingerprint(mol))


def drug_likeness(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0
    return int(
        Descriptors.MolWt(mol) <= 500 and
        Descriptors.MolLogP(mol) <= 5 and
        Descriptors.NumHDonors(mol) <= 5 and
        Descriptors.NumHAcceptors(mol) <= 10
    )


def swap_test(vec1, vec2, shots=1024):
    qc = QuantumCircuit(3, 1)
    qc.h(0)
    qc.ry(vec1[0], 1)
    qc.ry(vec2[0], 2)
    qc.cswap(0, 1, 2)
    qc.h(0)
    qc.measure(0, 0)

    backend = Aer.get_backend("qasm_simulator")
    result = backend.run(qc, shots=shots).result()
    counts = result.get_counts()
    return counts.get("0", 0) / shots


# =========================================
# MAIN PIPELINE
# =========================================

def run_pipeline(reference_smiles):

    print("🔬 Running pipeline for reference drug:", reference_smiles)

    # -----------------------------
    # STEP 1: Load Delaney dataset
    # -----------------------------
    delaney_url = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv"
    df = pd.read_csv(delaney_url)
    df = df[['smiles', 'measured log solubility in mols per litre']]
    df.rename(columns={'smiles': 'SMILES'}, inplace=True)

    df = df[df['SMILES'].apply(valid_smiles)].reset_index(drop=True)

    # -----------------------------
    # STEP 2: Fingerprints
    # -----------------------------
    df['fingerprint'] = df['SMILES'].apply(smiles_to_fp)
    df = df.dropna().reset_index(drop=True)

    X = np.stack(df['fingerprint'])

    # -----------------------------
    # STEP 3: Drug-likeness
    # -----------------------------
    df['drug_like'] = df['SMILES'].apply(drug_likeness)

    # -----------------------------
    # STEP 4: Toxicity model
    # -----------------------------
    y = (df['measured log solubility in mols per litre'] < -4).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    tox_model = RandomForestClassifier(n_estimators=100, random_state=42)
    tox_model.fit(X_train, y_train)

    df['toxicity_pred'] = tox_model.predict(X)

    # -----------------------------
    # STEP 5: ChEMBL Glioblastoma molecules
    # -----------------------------
    activity_client = new_client.activity
    target_client = new_client.target

    targets = target_client.search("glioblastoma")
    target_ids = [t['target_chembl_id'] for t in targets][:3]

    gbm_smiles = set()

    for tid in target_ids:
        acts = activity_client.filter(
            target_chembl_id=tid,
            standard_type="IC50"
        ).only(['canonical_smiles'])

        for a in acts:
            smi = a.get("canonical_smiles")
            if smi and valid_smiles(smi):
                gbm_smiles.add(smi)

    gbm_df = pd.DataFrame(list(gbm_smiles), columns=["SMILES"])
    gbm_df['fingerprint'] = gbm_df['SMILES'].apply(smiles_to_fp)
    gbm_df = gbm_df.dropna().reset_index(drop=True)

    X_gbm = np.stack(gbm_df['fingerprint'])

    # -----------------------------
    # STEP 6: Binding similarity
    # -----------------------------
    df['binding_probability'] = cosine_similarity(X, X_gbm).max(axis=1)

    # -----------------------------
    # STEP 7: Filter candidates
    # -----------------------------
    candidates = df[
        (df['drug_like'] == 1) &
        (df['toxicity_pred'] == 0)
    ].sort_values(by='binding_probability', ascending=False)

    top_candidates = candidates.head(5)

    # -----------------------------
    # STEP 8: Quantum preparation
    # -----------------------------
    X_quantum = np.stack(top_candidates['fingerprint'])

    pca = PCA(n_components=4)
    X_reduced = pca.fit_transform(X_quantum)

    ref_fp = smiles_to_fp(reference_smiles)
    ref_reduced = pca.transform([ref_fp[:X_quantum.shape[1]]])

    # -----------------------------
    # STEP 9: Quantum similarity
    # -----------------------------
    quantum_scores = []
    for vec in X_reduced:
        score = swap_test(ref_reduced[0][:2], vec[:2])
        quantum_scores.append(score)

    top_candidates = top_candidates.copy()
    top_candidates['quantum_similarity'] = quantum_scores

    # -----------------------------
    # STEP 10: Save output
    # -----------------------------
    output_file = "top_quantum_glioblastoma_candidates.csv"
    top_candidates[['SMILES', 'quantum_similarity']].to_csv(
        output_file, index=False
    )

    print("✅ Results saved to:", output_file)


# =========================================
# ENTRY POINT
# =========================================

if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("❌ Please provide reference drug SMILES")
        sys.exit(1)

    ref_smiles = sys.argv[1]
    run_pipeline(ref_smiles)

