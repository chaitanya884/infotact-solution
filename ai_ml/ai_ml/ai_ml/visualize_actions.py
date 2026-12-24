
import os
import numpy as np
import matplotlib.pyplot as plt

DATASET_DIR = "ai_ml/dataset"

action_counts = {}

episode_files = sorted(
    file for file in os.listdir(DATASET_DIR)
    if file.endswith(".npz")
)

for file in episode_files:
    path = os.path.join(DATASET_DIR, file)

    with np.load(path) as data:
        actions = data["actions"]

        for action in actions:
            action = int(action)
            action_counts[action] = action_counts.get(action, 0) + 1

if not action_counts:
    raise ValueError("No actions found in dataset.")

action_ids = sorted(action_counts.keys())
counts = [action_counts[action] for action in action_ids]

plt.figure(figsize=(8, 5))
plt.bar(action_ids, counts)

plt.xlabel("Action ID")
plt.ylabel("Number of occurrences")
plt.title("WorldForge Dataset - Action Distribution")
plt.xticks(action_ids)
plt.tight_layout()

plt.savefig("ai_ml/action_distribution.png")
plt.show()

print("Action distribution:", action_counts)
print("Graph saved to ai_ml/action_distribution.png")
