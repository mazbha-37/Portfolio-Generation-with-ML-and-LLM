from datetime import datetime
import json
import numpy as np
import pandas as pd
import joblib
# from transformers import pipeline  # For LLM (disabled for now)

# Load trained models
try:
    PROJECT_RANKER = joblib.load('models/project_ranker.pkl')
    SKILLS_CLASSIFIER = joblib.load('models/skills_classifier.pkl')
    SKILLS_MLB = joblib.load('models/skills_mlb.pkl')
    SKILLS_SCALER = joblib.load('models/skills_scaler.pkl')
    BEHAVIOR_CLASSIFIER = joblib.load('models/behavior_classifier.pkl')
    SKILLS_MAX_LEN = joblib.load('models/skills_max_len.pkl')
    print("✅ Models loaded successfully - using ML predictions.")
except Exception as e:
    print(f"❌ Error loading models: {e}. Falling back to rules.")
    # Define fallback rule functions here if needed (copy from original)

def predict_skills(lang_shares):
    try:
        if not lang_shares:
            raise ValueError("Empty lang_shares")
        
        # Create a feature vector that matches training (72 languages)
        # We need to convert lang_shares dict to a fixed-size vector
        # Since we don't have the exact vocab, we'll create one with common languages
        # and pad to 72 features
        common_languages = [
            'JavaScript', 'Python', 'Java', 'TypeScript', 'C#', 'PHP', 'C++', 'C', 
            'Shell', 'Ruby', 'Go', 'Rust', 'Swift', 'Kotlin', 'Scala', 'R',
            'HTML', 'CSS', 'SQL', 'Dart', 'Perl', 'Lua', 'Haskell', 'Clojure',
            'Elixir', 'F#', 'OCaml', 'Erlang', 'Julia', 'MATLAB', 'Groovy', 'PowerShell',
            'Objective-C', 'Assembly', 'Visual Basic', 'COBOL', 'Fortran', 'Pascal',
            'ActionScript', 'CoffeeScript', 'LiveScript', 'PureScript', 'Elm', 'Crystal',
            'Nim', 'Zig', 'D', 'Ada', 'Prolog', 'Scheme', 'Racket', 'Common Lisp',
            'Standard ML', 'ReasonML', 'PureScript', 'Idris', 'Agda', 'Coq',
            'Lean', 'Isabelle', 'Alloy', 'TLA+', 'B', 'Event-B', 'Z', 'VDM',
            'SPARK', 'Dafny', 'Whiley', 'Eiffel', 'Smalltalk', 'Self', 'Io', 'Factor'
        ]
        
        # Extend to exactly 72 languages if needed
        while len(common_languages) < SKILLS_MAX_LEN:
            common_languages.append(f'Lang_{len(common_languages)}')
        common_languages = common_languages[:SKILLS_MAX_LEN]
        
        # Create feature vector
        X = np.zeros((1, SKILLS_MAX_LEN))
        for i, lang in enumerate(common_languages):
            if lang in lang_shares:
                X[0, i] = lang_shares[lang]
        
        # Apply scaling as done during training
        X_scaled = SKILLS_SCALER.transform(X)
        
        y_pred = SKILLS_CLASSIFIER.predict(X_scaled)
        skills = SKILLS_MLB.inverse_transform(y_pred)[0]
        return list(skills)[:10]
        
    except Exception as e:
        print(f"❌ Skills prediction error: {e}. Using fallback.")
        # Fallback to original compute_skills
        sorted_langs = sorted(lang_shares.items(), key=lambda x: x[1], reverse=True)
        fallback_skills = [lang for lang, share in sorted_langs if share > 0.05][:10]
        print(f"🔄 Fallback Skills: {fallback_skills}")
        return fallback_skills

def predict_behavior(user_features):
    """Predict behavior using trained classifier (focus as example)."""
    X = np.array([[
        user_features['collaboration_index'],
        user_features['focus_hhi'],
        user_features['work_rhythm_cv'],
        user_features['stability_score'],
        user_features['communication_rate']
    ]])
    focus_pred = BEHAVIOR_CLASSIFIER.predict(X)[0]  # e.g., 'specialist'
    # Expand predictions for other labels if your model supports multi-output
    return {
        'focus': focus_pred,
        # Reuse rules for others temporarily (or predict if expanded)
        'collaboration_style': 'maintainer' if user_features['stability_score'] > 0.5 else ('team' if user_features['collaboration_index'] >= 0.5 else 'solo'),
        'work_rhythm': 'bursty' if user_features['work_rhythm_cv'] >= 1.0 else ('steady' if user_features['work_rhythm_cv'] < 0.5 else 'sporadic'),
        'stability': 'long-term projects' if user_features['stability_score'] > 0.5 else 'frequent exploration',
        'communication': 'high PR/issue engagement' if user_features['communication_rate'] > 0.5 else 'low engagement'
    }

# LLM temporarily disabled for model focus
# def generate_llm_summary(user_features):
#     # ... (LLM code here if needed later)

def generate_portfolio(user_data, repos_df, user_features, commit_contributions_by_repo=None):
    """Generate portfolio JSON using trained models."""
    if commit_contributions_by_repo is None:
        commit_contributions_by_repo = []
    
    # Ensure features for Project Ranker (6 features as trained)
    required_cols = ['stargazerCount', 'forkCount', 'recency_months', 'owner_boost', 'desc_len_norm', 'popularity_extra']
    for col in required_cols:
        if col not in repos_df.columns:
            repos_df[col] = 0.0  # Default
    
    # Predict top_projects using ranker
    if not repos_df.empty:
        features = repos_df[['stargazerCount', 'forkCount', 'recency_months', 'owner_boost', 'desc_len_norm', 'popularity_extra']].values
        scores = PROJECT_RANKER.predict(features)  # Ranking scores
        repos_df['predicted_score'] = scores
        repos_df = repos_df.sort_values('predicted_score', ascending=False)
        print(f"🔍 Model Prediction - Top Projects (by predicted score): {[proj['name'] for proj in repos_df.head(3).to_dict('records')]}")
    else:
        print("❌ No repos found - using empty top_projects")
    top_projects = repos_df.head(3).to_dict('records')  # Top 3 by predicted score
    
    # Predict skills and behavior
    skills = predict_skills(user_features['lang_shares'])
    behavior = predict_behavior(user_features)
    print(f"🔍 Model Prediction - Skills: {skills}")
    print(f"🔍 Model Prediction - Behavior Profile: {behavior}")
    
    # Calculate total statistics
    total_stars = int(repos_df['stargazerCount'].sum())
    total_forks = int(repos_df['forkCount'].sum())
    total_issues_solved = int(user_features['total_issues'] + user_features['total_issue_comments'])

    # Create a mapping of repo name to commit count
    repo_commit_map = {}
    for contribution in commit_contributions_by_repo:
        repo_name = contribution.get('repository', {}).get('name', '')
        commit_count = contribution.get('contributions', {}).get('totalCount', 0)
        repo_commit_map[repo_name] = commit_count

    # Revert to rule-based summary (LLM disabled)
    portfolio = {
        'name': user_data['name'] or user_data['login'],
        'avatarUrl': user_data.get('avatarUrl', ''),
        'headline': f"{user_data['login']} - Developer specializing in {', '.join(skills[:3])}",
        'summary': f"{user_data['name'] or user_data['login']} is a {'specialist' if behavior['focus'] == 'specialist' else 'generalist'} developer with {user_features['total_commits']} commits and {user_data['followers']['totalCount']} followers.",
        'location': user_data.get('location', ''),
        'websiteUrl': user_data.get('websiteUrl', ''),
        'skills': skills,
        'strengths': [f"Strong in {skill}" for skill in skills[:3]],  # Simple rule-based
        'behavior_profile': behavior,
        'top_projects': [
            {
                'name': proj['name'],
                'url': f"https://github.com/{user_data['login']}/{proj['name']}",
                'tech': [edge['node']['name'] for edge in proj['languages']['edges'][:3]],
                'highlights': [f"{proj['stargazerCount']} stars, updated {proj['recency_months']:.1f} months ago"],
                'impact': f"Popular repo with {proj['stargazerCount']} stars",
                'stars': proj['stargazerCount'],
                'role': 'owner' if not proj['isFork'] else 'contributor',
                'timeline': f"{proj['createdAt'][:10]} to {proj['updatedAt'][:10]}",
                'commits': repo_commit_map.get(proj['name'], 0),
                'forks': proj['forkCount'],
                'description': proj.get('description', ''),
                'primaryLanguage': proj.get('primaryLanguage', {}).get('name', '') if proj.get('primaryLanguage') else ''
            } for proj in top_projects
        ],
        'total_stats': {
            'followers': user_data['followers']['totalCount'],
            'total_stars': total_stars,
            'total_forks': total_forks,
            'total_commits': user_features['total_commits'],
            'total_pr_reviews': user_features['total_reviews'],
            'total_issues_solved': total_issues_solved
        },
        'meta': {
            'github_username': user_data['login'],
            'generated_at': datetime.now().isoformat()
        }
    }
    return portfolio

# Example usage
if __name__ == "__main__":
    # Import functions and load data for standalone usage
    from parse_and_extract import load_github_data, extract_repo_features, extract_user_features

    user_data, repos, contributions, commit_contributions_by_repo = load_github_data('final_striped_single.json')
    repos_df = extract_repo_features(repos)
    user_features = extract_user_features(contributions, repos_df, user_data)

    portfolio = generate_portfolio(user_data, repos_df, user_features, commit_contributions_by_repo)
    with open('portfolio.json', 'w') as f:
        json.dump(portfolio, f, indent=2)
    print("Generated portfolio.json")
