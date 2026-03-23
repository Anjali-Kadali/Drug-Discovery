import streamlit as st
import subprocess
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw
import os

# ---------------------------------
# Drug dictionary
# ---------------------------------
DRUG_SMILES = {
    "temozolomide": "CN1C(=O)NC(=O)N(C)C1=O",
    "carmustine": "ClCCNC(=O)N(NO)C=O",
    "lomustine": "ClCCNC(=O)N(NO)CCl"
}

st.set_page_config(page_title="Quantum Drug Discovery", layout="wide")

st.title("🧠 Quantum Drug Discovery for Glioblastoma")
st.markdown("User-selected drug → Classical ML → Quantum ML → Output")

# ---------------------------------
# Session state init
# ---------------------------------
if "run_done" not in st.session_state:
    st.session_state.run_done = False

# ---------------------------------
# User input
# ---------------------------------
drug_name = st.text_input(
    "Enter Drug Name (temozolomide / carmustine / lomustine)"
).lower()

custom_smiles = st.text_input(
    "Or enter custom SMILES (optional)"
)

reference_smiles = None

if drug_name in DRUG_SMILES:
    reference_smiles = DRUG_SMILES[drug_name]
elif custom_smiles.strip():
    reference_smiles = custom_smiles.strip()

# ---------------------------------
# Layout
# ---------------------------------
if reference_smiles:

    col1, col2 = st.columns(2)

    # -------- Input Drug --------
    with col1:
        st.subheader("🧪 Input Drug")

        mol = Chem.MolFromSmiles(reference_smiles)
        if mol:
            st.image(
                Draw.MolToImage(mol, size=(300, 300)),
                caption="Input Drug Structure"
            )
        else:
            st.error("Invalid SMILES")

    # -------- Run Button --------
    with col2:
        st.subheader("⚙️ Run Model")

        if st.button("Run Classical + Quantum Model"):
            st.session_state.run_done = False

            with st.spinner("Running core ML + Quantum pipeline..."):
                subprocess.run(
                    ["python", "complete_drug.py", reference_smiles],
                    check=True
                )

            st.session_state.run_done = True
            st.success("Model execution completed!")

# ---------------------------------
# Show results ONLY AFTER BUTTON CLICK
# ---------------------------------
if st.session_state.run_done:

    if os.path.exists("top_quantum_glioblastoma_candidates.csv"):

        st.subheader("🧬 Predicted Drug Candidates")

        df = pd.read_csv("top_quantum_glioblastoma_candidates.csv")

        for _, row in df.iterrows():
            st.markdown("---")
            st.write("**SMILES:**", row["SMILES"])
            st.write("**Quantum Similarity:**", round(row["quantum_similarity"], 4))

            mol = Chem.MolFromSmiles(row["SMILES"])
            if mol:
                st.image(
                    Draw.MolToImage(mol, size=(250, 250)),
                    caption="Predicted Drug Structure"
                )
    else:
        st.error("Result file not found. Please run the model.")
