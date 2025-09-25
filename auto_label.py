import json
import os
import pandas as pd
import numpy as np

# Reuse functions from generate_portfolio.py (copy them here for standalone)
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

def auto_label(raw_dir='curated_outputs/raw', output_dir='curated_outputs/auto_labeled'):
    os.makedirs(output_dir, exist_ok=True)
    
    for filename in os.listdir(raw_dir):
        if filename.endswith('.json'):
            input_path = os.path.join(raw_dir, filename)
            with open(input_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Reconstruct repos_df for sorting (since it's stored as list of dicts)
            repos_df = pd.DataFrame(data['repo_features'])
            if not repos_df.empty:
                # Ensure score is calculated if not present (fallback)
                if 'score' not in repos_df.columns:
                    # Simplified score calc (adapt from parse_and_extract if needed)
                    repos_df['score'] = (
                        0.45 * np.log1p(repos_df.get('stargazerCount', 0)) +
                        0.15 * np.log1p(repos_df.get('forkCount', 0))
                        # Add other terms if available
                    )
                repos_df = repos_df.sort_values('score', ascending=False)
            
            # Compute labels
            top_projects = repos_df.head(5)['name'].tolist() if not repos_df.empty else []  # Top 5 by score
            skills = compute_skills(data['user_features'].get('lang_shares', {}))
            behavior_profile = compute_behavior_labels(data['user_features'])
            
            # Fill labels
            data['labels'] = {
                'top_projects': top_projects,
                'skills': skills,
                'behavior_profile': behavior_profile
            }
            
            # Save to output
            output_path = os.path.join(output_dir, filename)
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
    
    print(f"Auto-labeled files saved to {output_dir}. Review and adjust manually as needed.")

if __name__ == "__main__":
    auto_label()
