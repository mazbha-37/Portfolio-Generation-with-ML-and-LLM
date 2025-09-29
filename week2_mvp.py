import json
import os
import random
from parse_and_extract import load_github_data, extract_repo_features, extract_user_features
from generate_portfolio import generate_portfolio
from render_pdf import create_portfolio_suite

OUTPUT_DIR = 'outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def process_multiple_users(input_json='final_striped_single.json', num_users=10):
    with open(input_json, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Limit to first 200 for testing
    data = data[:200]
    total_users = len(data)
    random_indices = random.sample(range(total_users), min(num_users, total_users))

    for i in random_indices:
        user_entry = data[i]
        if 'user_data' in user_entry:
            raw_user_data = user_entry['user_data']
        else:
            raw_user_data = user_entry
        
        user_data = raw_user_data
        repos = user_data['repositories']['nodes']
        contributions = user_data['contributionsCollection']
        commit_contribs = contributions.get('commitContributionsByRepository', [])
        repos_df = extract_repo_features(repos)
        user_features = extract_user_features(contributions, repos_df, user_data)
        
        portfolio = generate_portfolio(user_data, repos_df, user_features, commit_contribs)
        
        json_path = os.path.join(OUTPUT_DIR, f"user_{i}_{user_data['login']}.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(portfolio, f, indent=2)
        
        create_portfolio_suite(json_path)
    
    print(f"Processed {len(random_indices)} random users. Outputs in {OUTPUT_DIR}.")

if __name__ == "__main__":
    process_multiple_users()
