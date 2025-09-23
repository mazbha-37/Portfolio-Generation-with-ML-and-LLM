from datetime import datetime
import json

def compute_skills(lang_shares):
    """Rule-based skills: Top 6–10 languages by share, thresholded."""
    sorted_langs = sorted(lang_shares.items(), key=lambda x: x[1], reverse=True)
    skills = [lang for lang, share in sorted_langs if share > 0.05]  # Threshold 5%
    return skills[:10]  # Top 10 max

def compute_behavior_labels(user_features):
    """Rule-based behavior: Apply thresholds."""
    collab_idx = user_features['collaboration_index']
    focus_hhi = user_features['focus_hhi']
    work_cv = user_features['work_rhythm_cv']
    stability = user_features['stability_score']
    comm_rate = user_features['communication_rate']
    # Thresholds (calibrate on your data)
    collaboration_style = 'maintainer' if stability > 0.5 else ('team' if collab_idx >= 0.5 else 'solo')
    work_rhythm = 'bursty' if work_cv >= 1.0 else ('steady' if work_cv < 0.5 else 'sporadic')
    focus = 'specialist' if focus_hhi >= 0.5 else 'generalist'
    stability_label = 'long-term projects' if stability > 0.5 else 'frequent exploration'
    communication = 'high PR/issue engagement' if comm_rate > 0.5 else 'low engagement'  # Top quartile placeholder
    return {
        'collaboration_style': collaboration_style,
        'work_rhythm': work_rhythm,
        'focus': focus,
        'stability': stability_label,
        'communication': communication
    }

def generate_portfolio(user_data, repos_df, user_features, commit_contributions_by_repo=None):
    """Generate portfolio JSON matching your schema."""
    if commit_contributions_by_repo is None:
        commit_contributions_by_repo = []

    top_projects = repos_df.head(3).to_dict('records')  # Top 3 by score
    skills = compute_skills(user_features['lang_shares'])
    behavior = compute_behavior_labels(user_features)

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

    portfolio = {
        'name': user_data['name'] or user_data['login'],
        'avatarUrl': user_data.get('avatarUrl', ''),
        'headline': f"{user_data['login']} - Developer specializing in {', '.join(skills[:3])}",  # Rule-based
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
