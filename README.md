# CT_DNAm_mRNA_miRNA_predict_PT_DNAm
This code package implements Multi-DRSN, a multi-omics fusion deep network to predict paracancerous DNA methylation using cancer tissue DNAm, mRNA and miRNA data, solving the shortage of matched CT-PT samples in TCGA cohorts.

## Datasets & Data Availability

The full-scale training data are derived from publicly available multi-omics resources. Each modality is provided as a tab-delimited feature matrix (samples × features):

| Dataset Name | Database Accession | Platform | Matched Tissue & Omics Types Types | Official Link |
| :--- | :--- | :--- | :--- | :--- |
|**TCGA-BRCA**|	`TCGA-BRCA`|	Illumina 450K|	Matched Cancerous Tissue contains DNA Methylation (DNAm), mRNA, miRNA; Paracancerous Tissue contains only DNAm|	[TCGA-BRCA](https://portal.gdc.cancer.gov/projects/TCGA-BRCA)|
|**TCGA-THCA**|	`TCGA-THCA`|	Illumina 450K|	Matched Cancerous Tissue contains DNA Methylation (DNAm), mRNA, miRNA; Paracancerous Tissue contains only DNAm|	[TCGA-THCA](https://portal.gdc.cancer.gov/projects/TCGA-THCA)|
|**GEO-BRCA**|	`GSE66695`|	Illumina 450K|	BRCA tissue DNA methylation data, used for independent differential methylation validation|	[GSE66695](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE66695)|
|**GEO-THCA**|	`GSE86961`|	Illumina 450K|	THCA tissue DNA methylation data, used for independent differential methylation validation|	[GSE86961](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE86961)|

## Demo Data for Quick Verification

To facilitate rapid testing of the training and multi-omics fusion pipeline, we have provided a synchronized sample subset inside the `data/` directory.

**Data Provenance & Biology Note:**

These demonstration files contain a minimal synthetic subset of 10 samples × 100 features for each modality, designed to verify that the full pipeline (data loading → 5-fold cross-validation → model training → inference) runs end-to-end on a standard CPU within minutes. They are not intended for biological interpretation.

## Running the Pipeline with Demo Data

If you want to quickly verify the core CentralNet-RSNet model using the provided demo files, you need to configure the file path pointers inside your `train_RsNet.py` (or your main execution script).

Open your `train_RsNet.py` and modify the input data path configurations to look like this:

```python
# =====================================================================
# DATA PATH CONFIGURATION (Switch to Demo Data for Rapid Verification)
# =============================================================
# Comment out the global full-matrix dataset path
# mRNA        = r"E:\Preprocessing_Data\BRCA\Predict_PT\BRCA_AE_mRNA_CT.txt"
# miRNA       = r"E:\Preprocessing_Data\BRCA\Predict_PT\BRCA_AE_miRNA_CT.txt"
# Methylation = r"E:\Preprocessing_Data\BRCA\Predict_PT\BRCA_Methylation_CT.txt"
# target      = r"E:\Preprocessing_Data\BRCA\Predict_PT\BRCA_Methylation_PT.txt"

# Point directly to your local demo data workspace
demo_data_dir = r"./data"

# Load the demo multi-omics matrix files
mRNA = pd.read_csv(os.path.join(demo_data_dir, “Jap_mRNA.txt”), sep='\t', index_col=0)
miRNA = pd.read_csv(os.path.join(demo_data_dir, "Jap_miRNA.txt"), sep='\t', index_col=0)
Methylation = pd.read_csv(os.path.join(demo_data_dir, "Jap_Methylation_CT.txt"), sep='\t', index_col=0)
target = pd.read_csv(os.path.join(demo_data_dir, "Jap_Methylation_PT.txt"), sep='\t', index_col=0)
```

Then run the main training script via your terminal command line:
```bash
python train_RsNet.py
```

After training completes, generate the held-out prediction matrix by running:
```bash
python output_MAE.py
```

This will produce `multi_RSnet_Predict_PT_MAE.txt` (the predicted Methylation-PT matrix) along with model weight checkpoints under `weights`.
