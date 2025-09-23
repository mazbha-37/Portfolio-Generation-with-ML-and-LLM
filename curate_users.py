import json
import os

def curate_user(data_path, edit_suggestions=None):
    """Lightly edit portfolio for curation."""
    with open(data_path, 'r') as f:
        portfolio = json.load(f)
    # Example edits: Adjust skills/behavior if needed
    if edit_suggestions:
        portfolio['skills'] = edit_suggestions.get('skills', portfolio['skills'])
        portfolio['behavior_profile']['focus'] = edit_suggestions.get('focus', portfolio['behavior_profile']['focus'])
    return portfolio

def curate_multiple_users(base_json_path, output_dir, num_users=200):
    """Curate multiple users from JSON array."""
    with open(base_json_path, 'r') as f:
        data = json.load(f)  # Assuming array of users
    curated = []
    for i, user_data in enumerate(data[:num_users]):
        # Simulate light edits (e.g., based on manual review)
        edits = {
            'skills': ['TypeScript', 'React'] if i % 2 == 0 else ['Python', 'Django'],  # Placeholder
            'focus': 'specialist' if i % 3 == 0 else 'generalist'
        }
        portfolio = curate_user(f"user_{i}.json", edits)  # Assuming per-user JSONs
        curated.append(portfolio)
        with open(os.path.join(output_dir, f"curated_{i}.json"), 'w') as f:
            json.dump(portfolio, f, indent=2)
    print(f"Curated {len(curated)} users to {output_dir}")

# Example usage
curate_multiple_users('final_striped.json', 'curated_outputs', 200)  # Adapt for your structure
