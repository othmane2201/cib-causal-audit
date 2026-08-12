import pickle
import os
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score

def get_node_features(G, nodes, name):
    """Extraire degree et strength pour chaque node."""
    features = {}
    for node in nodes:
        if node in G:
            degree = G.degree(node)
            strength = sum(d.get('weight', 1) 
                          for _, _, d in G.edges(node, data=True))
        else:
            degree = 0
            strength = 0
        features[node] = {f'{name}_degree': degree, 
                         f'{name}_strength': strength}
    return pd.DataFrame(features).T

def evaluate_signals(data, signals_to_use, label):
    """Audit causal : évaluer avec subset de signaux sur 5 splits."""
    labels = data['labels']
    splits = data['splits']
    nodes = list(data['graph'].nodes())
    
    # Construire features pour tous les signaux demandés
    feat_list = []
    for sig in signals_to_use:
        G = data[sig]
        feat = get_node_features(G, nodes, sig)
        feat_list.append(feat)
    
    if feat_list:
        X = pd.concat(feat_list, axis=1).fillna(0)
    else:
        X = pd.DataFrame(np.zeros((len(nodes), 1)), index=nodes)
    
    y = pd.Series(labels, index=nodes)
    
    f1s, precs, recs = [], [], []
    for split_id in range(5):
        train_idx = splits[split_id]['train']
        test_idx = splits[split_id]['test']
        
        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]
        X_test = X.iloc[test_idx]
        y_test = y.iloc[test_idx]
        
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        
        f1s.append(f1_score(y_test, y_pred, average='macro'))
        precs.append(precision_score(y_test, y_pred, average='macro', 
                                     zero_division=0))
        recs.append(recall_score(y_test, y_pred, average='macro'))
    
    f1_mean, f1_std = np.mean(f1s), np.std(f1s)
    print(f"  {label}: F1={f1_mean:.4f}±{f1_std:.4f}")
    return f1_mean, f1_std

all_signals = ['coRT', 'coURL', 'hashSeq', 'fastRT', 'tweetSim']
results = {}

for campaign in ['russia', 'UAE', 'cuba', 'iran', 'venezuela', 'china']:
    print(f"\n=== {campaign} ===")
    path = os.path.expanduser(
        f"~/cib-causal-audit/data/IOHunter/data/processed/{campaign}/0.7_datasets.pkl")
    
    with open(path, 'rb') as f:
        data = pickle.load(f)
    
    labels = data['labels']
    print(f"IO: {int((labels==1).sum())} | Organic: {int((labels==0).sum())}")
    
    campaign_results = {}
    
    # Full model
    f1, std = evaluate_signals(data, all_signals, "Full model")
    campaign_results['full'] = (f1, std)
    
    # Ablation par signal
    for sig in all_signals:
        remaining = [s for s in all_signals if s != sig]
        f1_abl, std_abl = evaluate_signals(data, remaining, f"w/o {sig}")
        campaign_results[f'no_{sig}'] = (f1_abl, std_abl)
        delta = (f1 - f1_abl) * 100
        print(f"    → Causal load {sig}: {delta:+.2f} pp")
    
    results[campaign] = campaign_results

# Tableau récapitulatif
print("\n\n=== TABLEAU CAUSAL LOAD (delta F1 en pp) ===")
print(f"{'Signal':<12}", end="")
for c in ['russia', 'UAE', 'cuba', 'iran', 'venezuela', 'china']:
    print(f"{c:>12}", end="")
print()

for sig in all_signals:
    print(f"{sig:<12}", end="")
    for c in ['russia', 'UAE', 'cuba', 'iran', 'venezuela', 'china']:
        if c in results:
            f1_full = results[c]['full'][0]
            f1_abl = results[c][f'no_{sig}'][0]
            delta = (f1_full - f1_abl) * 100
            print(f"{delta:>+12.2f}", end="")
    print()

# Sauvegarder
rows = []
for campaign, camp_res in results.items():
    f1_full = camp_res['full'][0]
    for sig in all_signals:
        f1_abl = camp_res[f'no_{sig}'][0]
        rows.append({
            'campaign': campaign,
            'signal': sig,
            'f1_full': f1_full,
            'f1_ablated': f1_abl,
            'causal_load_pp': (f1_full - f1_abl) * 100
        })

df_results = pd.DataFrame(rows)
output = os.path.expanduser(
    "~/cib-causal-audit/cnt/results/cnt_iohunter_audit.csv")
df_results.to_csv(output, index=False)
print(f"\nSauvegardé: {output}")
