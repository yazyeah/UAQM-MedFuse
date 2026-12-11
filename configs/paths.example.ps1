# Example local environment configuration for UAQM-MedFuse.
# Copy to configs/paths.local.ps1 (git-ignored), edit placeholders, and dot-source:
#   . .\configs\paths.local.ps1

$env:UAQM_MIMIC_BP_ROOT = "<YOUR_LOCAL_MIMIC_BP_ROOT>"
$env:UAQM_VITALDB_ROOT  = "<YOUR_LOCAL_VITALDB_PREPARED_ROOT>"
$env:UAQM_OUTPUT_ROOT   = "./outputs"
$env:UAQM_DEVICE        = "cuda"
