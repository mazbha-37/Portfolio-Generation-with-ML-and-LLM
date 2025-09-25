import json
import os
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, ndcg_score
from generate_portfolio import PROJECT_RANKER, predict_skills, predict_behavior  # Import functions

# Load eval files (first 50 from curated)
eval_dir = 'curated_outputs/auto_labeled'
eval_files = [f for f in os.listdir(eval_dir) if f.startswith('curated_')][:50]

# Metrics
ndcg_scores = []
skills_f1 = []
behavior_f1 = []

for file in eval_files:
    with open(os.path.join(eval_dir, file), 'r', encoding='utf-8') as f:
        data = json.load(f)

    repos_df = pd.DataFrame(data['repo_features'])
    user_features = data['user_features']
    labels = data['labels']

    # Predict top_projects (NDCG)
    if not repos_df.empty and len(repos_df) > 1:  # Need >1 for NDCG
        features = repos_df[['stargazerCount', 'forkCount', 'recency_months', 'recency_boost', 'owner_boost', 'desc_len_norm', 'popularity_extra']].values
        scores = PROJECT_RANKER.predict_proba(features)[:, 1]
        repos_df['predicted_score'] = scores
        repos_df = repos_df.sort_values('predicted_score', ascending=False)
        predicted_top = [proj['name'] for proj in repos_df.head(3).to_dict('records')]
        actual_top = labels['top_projects'][:3]  # Assuming top 3 in labels
        # Binary relevance for NDCG (1 if in top, 0 otherwise)
        y_true = np.array([1 if repo['name'] in actual_top else 0 for repo in data['repo_features']])
        y_pred = np.array(scores)
        ndcg = ndcg_score(y_true.reshape(1, -1), y_pred.reshape(1, -1), k=3)
        ndcg_scores.append(ndcg)
    else:
        print(f"Skipping NDCG for {file} - insufficient repos")

    # Predict skills (F1)
    if user_features['lang_shares']:
        predicted_skills = predict_skills(user_features['lang_shares'])
        actual_skills = labels.get('skills', [])
        # Use sklearn's multi-label F1 (macro average for simplicity)
        from sklearn.preprocessing import MultiLabelBinarizer
        mlb = MultiLabelBinarizer()
        all_skills = list(set(predicted_skills + actual_skills))
        mlb.fit([all_skills])
        y_pred = mlb.transform([predicted_skills])
        y_true = mlb.transform([actual_skills])
        f1 = f1_score(y_true, y_pred, average='macro')  # Proper F1
        skills_f1.append(f1)
    else:
        print(f"Skipping skills for {file} - empty lang_shares")

    # Predict behavior (F1)
    predicted_behavior = predict_behavior(user_features)
    actual_behavior = labels.get('behavior_profile', {})
    pred_focus = predicted_behavior['focus']
    actual_focus = actual_behavior.get('focus', 'generalist')
    behavior_f1.append(1.0 if pred_focus == actual_focus else 0.0)

# Average metrics
avg_ndcg = np.mean(ndcg_scores) if ndcg_scores else 0.0
avg_skills_f1 = np.mean(skills_f1)
avg_behavior_f1 = np.mean(behavior_f1)

print(f"🔍 Avg NDCG@3 (Top Projects): {avg_ndcg:.2f}")
print(f"🔍 Avg Skills F1: {avg_skills_f1:.2f}")
print(f"🔍 Avg Behavior F1: {avg_behavior_f1:.2f}")
print("✅ Models are accurate if NDCG >0.8, Skills F1 >0.7, Behavior F1 >0.8.")
