import json
import pandas as pd
import numpy as np
from datetime import datetime

def load_github_data(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Handle both single-user and multi-user formats
    if isinstance(data, list) and len(data) > 0:
        first_item = data[0]
        if 'user_data' in first_item:
            # Multi-user format (original final_striped.json)
            user_data = first_item['user_data']
        else:
            # Single-user format (final_striped_single.json)
            user_data = first_item
    else:
        # Fallback for direct user_data structure
        user_data = data

    repos = user_data['repositories']['nodes']
    contributions = user_data['contributionsCollection']

    # Extract commit contributions by repository if available
    commit_contributions_by_repo = []
    if 'contributionsCollection' in user_data:
        contributions = user_data['contributionsCollection']
        if 'commitContributionsByRepository' in contributions:
            commit_contributions_by_repo = contributions['commitContributionsByRepository']

    return user_data, repos, contributions, commit_contributions_by_repo

def extract_repo_features(repos):
    df = pd.DataFrame(repos)
    if df.empty:
        # Add expected columns with NaN or defaults
        for col in ['recency_months', 'recency_boost', 'owner_boost', 'desc_len_norm', 'popularity_extra', 'stars', 'forks', 'score']:
            df[col] = np.nan
        return df.sort_values('score', ascending=False)  # Empty, but with columns
    
    def calculate_recency(updated_at):
        try:
            dt = datetime.fromisoformat(updated_at.replace('Z', '+00:00'))
        except ValueError:
            dt = datetime.fromisoformat(updated_at)
        return (datetime.now() - dt.replace(tzinfo=None)).days / 30
    df['recency_months'] = df.apply(lambda row: calculate_recency(row['updatedAt']), axis=1)
    df['recency_boost'] = 1 / (1 + df['recency_months'])
    df['owner_boost'] = df['isFork'].apply(lambda x: 0 if x else 1)
    df['desc_len_norm'] = df['description'].apply(lambda d: min(len(d or ''), 200) / 200)
    df['popularity_extra'] = df.get('_popularity_score', [0] * len(df))
    df['stars'] = df['stargazerCount']
    df['forks'] = df['forkCount']
    df['score'] = (
        0.45 * np.log1p(df['stars']) +
        0.15 * np.log1p(df['forks']) +
        0.15 * df['recency_boost'] +
        0.15 * df['owner_boost'] +
        0.10 * df['desc_len_norm'] +
        0.10 * df['popularity_extra']
    )
    return df.sort_values('score', ascending=False)

def extract_user_features(contributions, repos_df, user_data):
    total_commits = contributions['totalCommitContributions']
    total_prs = contributions['totalPullRequestContributions']
    total_reviews = contributions['totalPullRequestReviewContributions']
    total_issues = contributions['totalIssueContributions']
    total_issue_comments = user_data['totalIssueComments']['totalCount']
    collaboration_index = (total_prs + total_issues + total_reviews) / max(1, total_commits + total_prs + total_issues + total_reviews)
    lang_shares = {}
    for _, row in repos_df.iterrows():
        for edge in row['languages']['edges']:
            lang = edge['node']['name']
            size = edge['size']
            lang_shares[lang] = lang_shares.get(lang, 0) + size
    total_size = sum(lang_shares.values())
    lang_shares = {k: v / total_size for k, v in lang_shares.items()} if total_size > 0 else {}
    work_rhythm_cv = 0.5
    focus_hhi = sum(v**2 for v in lang_shares.values())
    stability_score = 0.8
    communication_rate = total_issue_comments / max(1, total_prs + total_issues)
    return {
        'collaboration_index': collaboration_index,
        'work_rhythm_cv': work_rhythm_cv,
        'focus_hhi': focus_hhi,
        'stability_score': stability_score,
        'communication_rate': communication_rate,
        'lang_shares': lang_shares,
        'total_commits': total_commits,
        'total_prs': total_prs,
        'total_reviews': total_reviews,
        'total_issues': total_issues,
        'total_issue_comments': total_issue_comments
    }

user_data, repos, contributions, commit_contributions_by_repo = load_github_data('final_striped_single.json')
repos_df = extract_repo_features(repos)
user_features = extract_user_features(contributions, repos_df, user_data)
print("Extracted features for user:", user_data['login'])