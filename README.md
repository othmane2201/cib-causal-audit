[![DOI](https://zenodo.org/badge/1331978689.svg)](https://doi.org/10.5281/zenodo.21903492)

# CIB Causal Audit

Code and results for the paper:
**"Are Behavioral Evidence Claims in CIB Detection Load-Bearing?
A Causal Audit of Coordination Signals Across Six Influence Operation Campaigns"**

Submitted to IEEE Transactions on Computational Social Systems.

## Datasets

- IOHunter (6 campaigns): https://zenodo.org/records/13357621 (CC BY 4.0)
- IRA/FiveThirtyEight: https://github.com/fivethirtyeight/russian-troll-tweets

## Usage

```bash
pip install -r requirements.txt

# Run causal audit on all campaigns
cd detectors/InfoOpsGFM/src
for dataset in russia UAE cuba iran venezuela china; do
    python run_MultiModalGNN_CrossAttention.py \
        --dataset $dataset --lr 1e-2 --early 30 --gnn sage
done

# Compute Jaccard and gamma_s
python audit/r6_jaccard_joint.py

# Generate figures
python paper/generate_figures.py
```

## Results

Raw results per campaign are in `results/`.
