#!/usr/bin/env python3
"""Generate benchmark PNG — before/after fix comparison + roadmap"""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

with open('/home/irfanmahir/Desktop/infernix-rs/benchmark_data.json') as f:
    data = json.load(f)

plt.style.use('dark_background')
fig = plt.figure(figsize=(20, 12))
gs = fig.add_gridspec(2, 2, height_ratios=[2, 1], hspace=0.35, wspace=0.3)

ax1 = fig.add_subplot(gs[0, :])   # Main bar chart
ax2 = fig.add_subplot(gs[1, 0])   # Roadmap
ax3 = fig.add_subplot(gs[1, 1])   # Test results

# ══════════════════════════════════════════════════════════════
# TOP: Horizontal bar chart — all systems
# ══════════════════════════════════════════════════════════════
labels = []
values = []
colors = []

# Reference
for name, info in data['reference_systems'].items():
    labels.append(name)
    values.append(info['tok_s'])
    colors.append('#4a9eff')

# Before fix
for name, info in data['measured_before_fix'].items():
    labels.append(name)
    values.append(info['tok_s'])
    colors.append('#ff6b6b')

# After fix
for name, info in data['measured_after_fix'].items():
    labels.append(name)
    values.append(info['tok_s'])
    colors.append('#2ed573')

y_pos = np.arange(len(labels))
bars = ax1.barh(y_pos, values, color=colors, edgecolor='#ffffff22',
                linewidth=1.5, height=0.6, zorder=3)

# Hatching for reference
for i, bar in enumerate(bars):
    if i < len(data['reference_systems']):
        bar.set_hatch('//')
        bar.set_alpha(0.6)

# Value labels
for bar, val in zip(bars, values):
    ax1.text(val + 5, bar.get_y() + bar.get_height()/2,
             f'{val:.0f} tok/s', va='center', ha='left', fontsize=13,
             fontweight='bold', color='white', zorder=4)

# Separator
n_ref = len(data['reference_systems'])
ax1.axhline(y=n_ref - 0.5, color='#ffffff33', linewidth=2, linestyle='--')

# Section labels
ax1.text(-30, n_ref/2 - 0.5, "COMPETITORS", fontsize=9, fontweight='bold',
         color='#4a9eff', ha='right', va='center', rotation=90)
ax1.text(-30, n_ref + 1, "INFERNIX", fontsize=9,
         fontweight='bold', color='#2ed573', ha='right', va='center', rotation=90)

# Arrow showing improvement direction
ax1.annotate('', xy=(300, n_ref + 0.5), xytext=(100, n_ref + 0.5),
             arrowprops=dict(arrowstyle='->', color='#ffd700', lw=3))
ax1.text(200, n_ref + 0.8, 'NEED +200 tok/s', fontsize=10, fontweight='bold',
         color='#ffd700', ha='center', va='bottom')

ax1.set_yticks(y_pos)
ax1.set_yticklabels(labels, fontsize=12, fontweight='bold')
ax1.invert_yaxis()
ax1.set_xlabel('Tokens per Second (tok/s)', fontsize=13, fontweight='bold', labelpad=10)
ax1.set_title(f'{data["title"]}\n{data["subtitle"]}',
              fontsize=16, fontweight='bold', pad=15, color='white')
ax1.grid(axis='x', alpha=0.15, zorder=0)
ax1.set_axisbelow(True)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.tick_params(colors='#888')

# ══════════════════════════════════════════════════════════════
# BOTTOM LEFT: Roadmap to 300 tok/s
# ══════════════════════════════════════════════════════════════
roadmap = data['roadmap_to_300']
stages = list(roadmap.keys())
stage_vals = list(roadmap.values())
stage_labels = ['Current\n(no opt)', '+CUDA\nGraphs', '+Optimized\nGEMM', '+Batching', 'All\nCombined']
stage_colors = ['#ff6b6b', '#ffa502', '#ffd700', '#2ed573', '#00ff88']

bars2 = ax2.bar(range(len(stages)), stage_vals, color=stage_colors,
                edgecolor='#ffffff22', linewidth=1.5, width=0.7, zorder=3)

for bar, val in zip(bars2, stage_vals):
    ax2.text(bar.get_x() + bar.get_width()/2, val + 5,
             f'{val}', ha='center', va='bottom', fontsize=12,
             fontweight='bold', color='white')

ax2.axhline(y=300, color='#ff4757', linewidth=2, linestyle=':', alpha=0.7)
ax2.text(len(stages)-0.5, 305, 'TARGET 300', fontsize=10, fontweight='bold',
         color='#ff4757', ha='right', va='bottom')

ax2.set_xticks(range(len(stages)))
ax2.set_xticklabels(stage_labels, fontsize=9, fontweight='bold')
ax2.set_ylabel('tok/s', fontsize=12, fontweight='bold')
ax2.set_title('ROADMAP TO 300 tok/s', fontsize=13, fontweight='bold', color='#ffd700')
ax2.grid(axis='y', alpha=0.15, zorder=0)
ax2.set_axisbelow(True)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.tick_params(colors='#888')

# ══════════════════════════════════════════════════════════════
# BOTTOM RIGHT: Fix summary + test results
# ══════════════════════════════════════════════════════════════
ax3.axis('off')

before = data['test_results']['before']
after = data['test_results']['after']

fixes = data['fixes_applied']
fix_lines = []
for name, info in fixes.items():
    icon = "FIXED" if info['status'] == 'FIXED' else "PARTIAL"
    tests = f" ({info['tests_fixed']} tests)" if 'tests_fixed' in info else ""
    fix_lines.append(f"  [{icon}]{tests} {name}")

report = (
    f"TESTS: {before['passed']}/{before['total']} -> {after['passed']}/{after['total']} passed\n"
    f"\nFIXES APPLIED:\n" + "\n".join(fix_lines) +
    f"\n\nREMAINING BOTTLENECKS:\n"
    f"  1. No CUDA graphs (~1ms launch overhead/token)\n"
    f"  2. GEMV kernel not using tensor cores\n"
    f"  3. No continuous batching\n"
    f"  4. MoE: all experts in VRAM (OOM on 8GB)"
)

ax3.text(0.05, 0.95, report, transform=ax3.transAxes,
         fontsize=9, fontfamily='monospace', color='#99ff99',
         ha='left', va='top', linespacing=1.4,
         bbox=dict(boxstyle='round,pad=0.6', facecolor='#1a1a2e', edgecolor='#2ed573', alpha=0.9))

# Bottom stamp
fig.text(0.02, 0.005,
         f"Date: {data['date']}  |  GPU: {data['gpu']}  |  Model: {data['model']}\n"
         "Competitor numbers: published web benchmarks (NOT our measurements)  |  Infernix: real `infernix bench` CLI",
         fontsize=8, fontfamily='monospace', color='#555', ha='left', va='bottom')

plt.savefig('/home/irfanmahir/Desktop/infernix-rs/benchmark_results.png',
            dpi=150, bbox_inches='tight', facecolor='#0d1117', edgecolor='none')
print("Saved benchmark_results.png")
