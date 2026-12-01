import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

if not os.path.exists('../data/qlearning_returns_with_ci.csv') or not os.path.exists('../data/convergence_summary.csv'):
    print("ERROR: CSV files not found. Please ensure they are in the same directory as this script.")
    exit()

df_returns = pd.read_csv('../data/qlearning_returns_with_ci.csv')
df_conv = pd.read_csv('../data/convergence_summary.csv')

maps = ['Easy', 'Medium', 'Hard']
colors = {'default': 'tab:blue', 'improved_reward': 'tab:green', 'bad_reward': 'tab:red'}
map_colors = {'Easy': 'tab:blue', 'Medium': 'tab:orange', 'Hard': 'tab:purple'}

base_alpha = 0.1
base_gamma = 0.9
base_eps = 0.995

print("Plotting 1: Return Curves...")
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

for i, m in enumerate(maps):
    ax = axes[0, i]
    for preset in ['default', 'improved_reward']:
        sub = df_returns[
            (df_returns['Map'] == m) &
            (df_returns['Reward preset'] == preset) &
            (df_returns['Alpha'] == base_alpha) &
            (df_returns['Gamma'] == base_gamma) &
            (df_returns['Epsilon decay'] == base_eps)
            ]
        if len(sub) == 0:
            continue
        ax.plot(sub['Episode group'], sub['Mean'], label=preset, color=colors[preset], linewidth=1.5)
        ax.fill_between(sub['Episode group'], sub['CI_lower'], sub['CI_upper'], alpha=0.1, color=colors[preset])
    ax.set_title(f'{m}', fontsize=14)
    ax.set_xlabel('Episode')
    if i == 0:
        ax.set_ylabel('Avg Return (default/improved)')
    ax.legend()
    ax.grid(alpha=0.3)

for i, m in enumerate(maps):
    ax = axes[1, i]
    sub = df_returns[
        (df_returns['Map'] == m) &
        (df_returns['Reward preset'] == 'bad_reward') &
        (df_returns['Alpha'] == base_alpha) &
        (df_returns['Gamma'] == base_gamma) &
        (df_returns['Epsilon decay'] == base_eps)
        ]
    if len(sub) == 0:
        continue
    ax.plot(sub['Episode group'], sub['Mean'], label='bad_reward', color='tab:red', linewidth=1.5)
    ax.fill_between(sub['Episode group'], sub['CI_lower'], sub['CI_upper'], alpha=0.1, color='tab:red')
    ax.set_title(f'{m} - bad_reward (different scale)', fontsize=12)
    ax.set_xlabel('Episode')
    if i == 0:
        ax.set_ylabel('Avg Return (bad_reward)')
    ax.legend()
    ax.grid(alpha=0.3)

fig.suptitle('Episodic Return, alpha=0.1, gamma=0.9, eps decay=0.995 (mean, 95% CI, 20 seeds)', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('1_return_curves.png', dpi=300, bbox_inches='tight')
plt.close()

print("Plotting 2: Convergence vs Epsilon Decay...")
fig, ax = plt.subplots(figsize=(8, 6))

for m in maps:
    sub = df_conv[
        (df_conv['Map'] == m) &
        (df_conv['Test'] == 'EPSILON_REWARD') &
        (df_conv['Reward preset'] == 'default')
        ].sort_values('Epsilon decay')

    if len(sub) == 0:
        continue
    yerr = sub['CI_upper'] - sub['Mean_convergence']
    ax.errorbar(sub['Epsilon decay'], sub['Mean_convergence'], yerr=yerr,
                marker='o', label=m, color=map_colors[m], capsize=5)

ax.set_xlabel('Epsilon Decay Rate', fontsize=12)
ax.set_ylabel('Mean Convergence Episode', fontsize=12)
ax.set_title('Convergence Episode vs Epsilon Decay (default preset)', fontsize=14)
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('2_convergence_speed.png', dpi=300, bbox_inches='tight')
plt.close()

print("Plotting 3: Delivery Rate...")
fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(maps))
width = 0.25

delivery_default = [100, 100, 100]
delivery_improved = [100, 100, 100]
delivery_bad = [37, 6, 0]

rects1 = ax.bar(x - width, delivery_default, width, label='default', color='tab:blue')
rects2 = ax.bar(x, delivery_improved, width, label='improved_reward', color='tab:green')
rects3 = ax.bar(x + width, delivery_bad, width, label='bad_reward', color='tab:red')

ax.set_ylabel('Delivery Rate (%)', fontsize=12)
ax.set_title('Delivery Rate (%) - Successful Delivery', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(maps)
ax.set_ylim(0, 115)
ax.legend()
ax.grid(axis='y', alpha=0.3)

def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height}%',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)

autolabel(rects1)
autolabel(rects2)
autolabel(rects3)

plt.tight_layout()
plt.savefig('3_delivery_rate.png', dpi=300, bbox_inches='tight')
plt.close()

print("Plotting 4: Fast convergence but wrong policy...")
fig, ax = plt.subplots(figsize=(8, 6))

presets = ['default', 'improved', 'bad_reward']
values = [588.5, 1948.5, 301.0]
colors_bar = ['tab:blue', 'tab:green', 'tab:red']

bars = ax.bar(presets, values, color=colors_bar, width=0.6)

for bar, v in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 50, f'{v:.0f}', ha='center', fontsize=12, fontweight='bold')

ax.set_ylabel('Convergence Episode', fontsize=12)
ax.set_title('Hard map, alpha=0.1: bad_reward "converges" fastest', fontsize=14)
ax.set_ylim(0, 2200)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('4_convergence_fastest_wrong.png', dpi=300, bbox_inches='tight')
plt.close()

print("\n=== DONE ===")
print("4 images saved to the current directory:")
print("1. 1_return_curves.png")
print("2. 2_convergence_speed.png")
print("3. 3_delivery_rate.png")
print("4. 4_convergence_fastest_wrong.png")