# Run this to test MVP
from parse_and_extract import load_github_data, extract_repo_features, extract_user_features
from generate_portfolio import generate_portfolio
from render_pdf import render_pdf
import json

# Load and process
user_data, repos, contributions, commit_contributions_by_repo = load_github_data('final_striped_single.json')
repos_df = extract_repo_features(repos)
user_features = extract_user_features(contributions, repos_df, user_data)

# Generate JSON
portfolio = generate_portfolio(user_data, repos_df, user_features, commit_contributions_by_repo)
with open('portfolio.json', 'w') as f:
    json.dump(portfolio, f, indent=2)

# Render PDFs
render_pdf('portfolio.json', 'minimal')
render_pdf('portfolio.json', 'modern')

print("Week 1 MVP complete: JSON and PDFs generated!")
