import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score, ndcg_score
from sklearn.preprocessing import MultiLabelBinarizer
import xgboost as xgb
import joblib
from transformers import pipeline  # For LLM prompting

# Directories
LABELED_DIR = 'curated_outputs/auto_labeled'
MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)

def load_labeled_data():
    data = []
    files = sorted([f for f in os.listdir(LABELED_DIR) if f.endswith('.json')])
    for filename in files:
        with open(os.path.join(LABELED_DIR, filename), 'r', encoding='utf-8') as f:
            item = json.load(f)
            data.append(item)
    # Split: first 100 train, next 50 eval (adjust as needed)
    train_data = data[:100]
    eval_data = data[100:150]
    return train_data, eval_data

# Project Ranker: Prepare data for binary classification (is top project)
def prepare_project_data(data_list):
    X, y = [], []
    for item in data_list:
        repos_df = pd.DataFrame(item['repo_features'])
        labels = item['labels']['top_projects']
        if repos_df.empty:
            continue
        # Features: select relevant columns
        features = repos_df[['stargazerCount', 'forkCount', 'recency_months', 'recency_boost', 'owner_boost', 'desc_len_norm', 'popularity_extra']].values
        # Labels: 1 if in top_projects, 0 otherwise
        targets = [1 if repo['name'] in labels else 0 for repo in item['repo_features']]
        X.extend(features)
        y.extend(targets)
    return np.array(X), np.array(y)

# Skills Classifier: Multi-label on lang_shares
def prepare_skills_data(data_list):
    X, y = [], []
    for item in data_list:
        lang_shares = list(item['user_features'].get('lang_shares', {}).values())
        if not lang_shares:
            lang_shares = [0.0]  # Default for empty
        X.append(lang_shares)
        y.append(item['labels']['skills'])
    # Compute global max_len
    max_len = max(len(x) for x in X) if X else 0
    # Pad X
    X_padded = np.array([np.pad(x, (0, max_len - len(x)), constant_values=0) for x in X]) if X else np.array([])
    # Binarize y
    mlb = MultiLabelBinarizer()
    y_bin = mlb.fit_transform(y) if y else np.array([])
    return X_padded, y_bin, mlb, max_len  # Return max_len

# Behavior Classifier: Classify focus as example (multi-class)
def prepare_behavior_data(data_list):
    X, y = [], []
    for item in data_list:
        features = [
            item['user_features']['collaboration_index'],
            item['user_features']['focus_hhi'],
            item['user_features']['work_rhythm_cv'],
            item['user_features']['stability_score'],
            item['user_features']['communication_rate']
        ]
        X.append(features)
        y.append(item['labels']['behavior_profile']['focus'])  # e.g., 'specialist' or 'generalist'
    return np.array(X), np.array(y)

def train_project_ranker(X_train, y_train, X_eval, y_eval):
    model = xgb.XGBClassifier(objective='binary:logistic', n_estimators=100)
    model.fit(X_train, y_train)
    y_pred = model.predict_proba(X_eval)[:, 1]  # Probabilities for ranking
    # Evaluate with NDCG@3
    # Reshape for ndcg (assuming per-user grouping, simplified here)
    ndcg = ndcg_score(y_eval.reshape(1, -1), y_pred.reshape(1, -1), k=3)
    print(f"Project Ranker NDCG@3: {ndcg}")
    joblib.dump(model, os.path.join(MODEL_DIR, 'project_ranker.pkl'))
    return model

def train_skills_classifier(X_train, y_train, X_eval, y_eval, mlb):
    model = OneVsRestClassifier(LogisticRegression())
    model.fit(X_train, y_train)
    y_pred = model.predict(X_eval)
    f1 = f1_score(y_eval, y_pred, average='micro')
    print(f"Skills Classifier F1: {f1}")
    joblib.dump(model, os.path.join(MODEL_DIR, 'skills_classifier.pkl'))
    joblib.dump(mlb, os.path.join(MODEL_DIR, 'skills_mlb.pkl'))
    return model

def train_behavior_classifier(X_train, y_train, X_eval, y_eval):
    model = DecisionTreeClassifier()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_eval)
    f1 = f1_score(y_eval, y_pred, average='macro')
    print(f"Behavior Classifier F1: {f1}")
    joblib.dump(model, os.path.join(MODEL_DIR, 'behavior_classifier.pkl'))
    return model

def llm_integration_example(user_features):
    # Simple prompting with a small model (e.g., GPT-2 for demo; replace with Llama-3 if setup allows)
    generator = pipeline('text-generation', model='gpt2')
    prompt = f"Generate a summary for a developer with skills {user_features['lang_shares']}:"
    summary = generator(prompt, max_length=50)[0]['generated_text']
    print(f"LLM Generated Summary: {summary}")
    # For fine-tuning (commented out - requires more setup):
    # from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    # model = AutoModelForCausalLM.from_pretrained('meta-llama/Llama-3-8b')
    # ... (prepare dataset, train with LoRA)

if __name__ == "__main__":
    train_data, eval_data = load_labeled_data()
    
    # For skills: Combine to compute consistent max_len and mlb
    all_data = train_data + eval_data
    X_all_skills, y_all_skills, mlb, max_len = prepare_skills_data(all_data)
    # Save max_len for prediction use
    np.save(os.path.join(MODEL_DIR, 'skills_max_len.npy'), np.array([max_len]))
    # Split back
    train_size = len(train_data)
    X_train_skills, X_eval_skills = X_all_skills[:train_size], X_all_skills[train_size:]
    y_train_skills, y_eval_skills = y_all_skills[:train_size], y_all_skills[train_size:]
    
    # Project Ranker
    X_train_proj, y_train_proj = prepare_project_data(train_data)
    X_eval_proj, y_eval_proj = prepare_project_data(eval_data)
    if len(X_train_proj) > 0:
        train_project_ranker(X_train_proj, y_train_proj, X_eval_proj, y_eval_proj)
    
    # Skills Classifier
    if len(X_train_skills) > 0:
        train_skills_classifier(X_train_skills, y_train_skills, X_eval_skills, y_eval_skills, mlb)
    
    # Behavior Classifier
    X_train_behav, y_train_behav = prepare_behavior_data(train_data)
    X_eval_behav, y_eval_behav = prepare_behavior_data(eval_data)
    if len(X_train_behav) > 0:
        train_behavior_classifier(X_train_behav, y_train_behav, X_eval_behav, y_eval_behav)
    
    # LLM Example (on first eval user)
    if eval_data:
        llm_integration_example(eval_data[0]['user_features'])
    
    print("Models trained and saved to models/.")
