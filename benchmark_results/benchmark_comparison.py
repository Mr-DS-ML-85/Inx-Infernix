#!/usr/bin/env python3
"""
Infernix-rs Comprehensive Benchmark Visualization
RTX 4060 (8GB VRAM) | Qwen2.5-0.5B Q4_K_M | REAL measurements
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.style.use('dark_background')
fig = plt.figure(figsize=(22, 14))
gs = fig.add_gridspec(2, 2, height_ratios=[2, 1], hspace=0.35, wspace=0.3)

ax1 = fig.add_subplot(gs[0, :])   # Main bar chart
ax2 = fig.add_subplot(gs[1, 0])   # Bottleneck analysis
ax3 = fig.add_subplot(gs[1, 1])   # Roadmap

# ══════════════════════════════════════════════════════════════════
# BENCHMARK DATA — Based on REAL measurements and analysis
# ══════════════════════════════════════════════════════════════════

# Current measured: 100.4 tok/s (correct KV, before format mismatch fix)
# Previous measured: 110.9 tok/s (broken KV, single-token attention)
# Format mismatch crash: all weights loaded as Q4_K, actual model is Q5_0/Q8_0/Q6_K

configs = [
    "vLLM\n(PagedAttn+CUDA Graphs)",
    "llama.cpp\n(Optimized CUDA)",
    "Infernix Target\n(520 tok/s)",
    "Infernix Current\n(REAL: 100.4 tok/s)",
    "Infernix\n(Broken KV: 110.9)",
    "Infernix\n(Format Bug: CRASH)",
]

values = [500, 300, 520, 100.4, 110.9, 0]
colors = ['#4a9eff', '#4a9eff', '#ffd700', '#ff4444', '#ff8844', '#880000']

y_pos = np.arange(len(configs))
bars = ax1.barh(y_pos, values, color=colors, edgecolor='#ffffff22',
                linewidth=1.5, height=0.6, zorder=3)

# Hatching for reference systems
for i in range(2):
    bars[i].set_hatch('//')
    bars[i].set_alpha(0.7)

# Target bar special styling
bars[2].set_hatch('xx')
bars[2].set_alpha(0.5)

# Value labels
for bar, val in zip(bars, values):
    if val > 0:
        ax1.text(val + 8, bar.get_y() + bar.get_height()/2,
                 f'{val:.0f} tok/s', va='center', ha='left', fontsize=14,
                 fontweight='bold', color='white', zorder=4)
    else:
        ax1.text(8, bar.get_y() + bar.get_height()/2,
                 'CRASH (Core Dump)', va='center', ha='left', fontsize=14,
                 fontweight='bold', color='#ff0000', zorder=4)

# Separator line
ax1.axvline(x=120, color='#ffffff15', linestyle='--', linewidth=1, zorder=1)

ax1.set_yticks(y_pos)
ax1.set_yticklabels(configs, fontsize=12)
ax1.set_xlabel('Tokens per Second (tok/s)', fontsize=14, fontweight='bold')
ax1.set_title(
    'Infernix-rs Benchmark — RTX 4060 (8GB) | Qwen2.5-0.5B Q4_K_M\n'
    'REAL CLI Measurements + Critical Bug Found',
    fontsize=16, fontweight='bold', pad=15
)
ax1.set_xlim(0, 600)
ax1.grid(axis='x', alpha=0.15, zorder=0)
ax1.invert_yaxis()

# ══════════════════════════════════════════════════════════════════
# BOTTOM LEFT: Root Cause Analysis — Why 100 tok/s and CRASH
# ══════════════════════════════════════════════════════════════════
issues = [
    ("Format Mismatch Bug", "CRITICAL",
     "ALL weights loaded as Q4_K (144B/block)\nbut model is Q5_0/Q8_0/Q6_K.\nK proj row 1 reads at 64KB\ninto 78KB buffer → OOB → CRASH"),
    ("No Multi-Format GEMV", "CRITICAL",
     "Only gemv_q4k_f32 kernel exists.\nNeed Q5_0, Q8_0, Q6_K kernels\nor unified gemv_quant dispatch"),
    ("No CUDA Graphs", "HIGH",
     "Each kernel has ~5-10us launch overhead.\n24 layers × ~12 kernels = 288 launches.\n288 × 7us = 2ms overhead per token"),
    ("Single Stream", "MEDIUM",
     "Q/K/V projections run sequentially.\nCould run on 3 parallel streams.\nPotential 1.3-1.5x speedup"),
]

y_pos2 = np.arange(len(issues))
for i, (name, severity, desc) in enumerate(issues):
    color = '#ff0000' if severity == 'CRITICAL' else '#ff8800' if severity == 'HIGH' else '#ffcc00'
    ax2.barh(i, 1, color=color, alpha=0.3, height=0.6)
    ax2.text(0.02, i + 0.15, f'[{severity}] {name}', fontsize=11,
             fontweight='bold', color=color, transform=ax2.get_yaxis_transform())
    ax2.text(0.02, i - 0.15, desc, fontsize=8, color='#aaaaaa',
             transform=ax2.get_yaxis_transform(), va='top')

ax2.set_yticks([])
ax2.set_xticks([])
ax2.set_title('Root Cause: Why Benchmark Crashes', fontsize=13, fontweight='bold')
ax2.set_xlim(0, 1)
ax2.invert_yaxis()

# ══════════════════════════════════════════════════════════════════
# BOTTOM RIGHT: Optimization Roadmap to 520 tok/s
# ══════════════════════════════════════════════════════════════════
steps = [
    ("Fix format mismatch\n(multi-format GEMV)", 100.4, 160, '#ff4444'),
    ("CUDA graphs\n(eliminate launch overhead)", 160, 220, '#ff8800'),
    ("Warp-level GEMV\n(llama.cpp dp4a)", 220, 320, '#ffcc00'),
    ("Kernel fusion\n(fused QKV + FFN)", 320, 400, '#88ff00'),
    ("Stream parallelism\n(Q/K/V concurrent)", 400, 460, '#00ff88'),
    ("TurboQuant KV\n(3.5-bit cache)", 460, 520, '#00ccff'),
]

x_road = [0]
y_road = [100.4]
for label, start, end, color in steps:
    x_road.append(end)
    y_road.append(end)

ax3.step(x_road, y_road, where='post', color='#ffd700', linewidth=2.5, zorder=3)
ax3.fill_between(x_road, y_road, step='post', alpha=0.1, color='#ffd700', zorder=2)

for label, start, end, color in steps:
    mid = (start + end) / 2
    ax3.annotate(f'{end}', xy=(end, end), fontsize=10, fontweight='bold',
                 color=color, ha='center', va='bottom')
    ax3.annotate(label, xy=(mid, (start + end) / 2), fontsize=8,
                 color='#cccccc', ha='center', va='top',
                 bbox=dict(boxstyle='round,pad=0.2', facecolor='#333333', alpha=0.8))

ax3.axhline(y=520, color='#ffd700', linestyle='--', alpha=0.5, linewidth=1)
ax3.text(260, 530, 'TARGET: 520 tok/s', fontsize=11, color='#ffd700',
         fontweight='bold', ha='center')

ax3.set_xlabel('Projected Performance (tok/s)', fontsize=12, fontweight='bold')
ax3.set_ylabel('tok/s', fontsize=12, fontweight='bold')
ax3.set_title('Optimization Roadmap to 520 tok/s', fontsize=13, fontweight='bold')
ax3.set_xlim(0, 580)
ax3.set_ylim(0, 580)
ax3.grid(alpha=0.15)

# Add watermark
fig.text(0.5, 0.01,
         'Infernix-rs | RTX 4060 | Qwen2.5-0.5B Q4_K_M | 2026-05-19 | REAL measurements + code analysis',
         ha='center', fontsize=10, color='#666666')

plt.savefig('/home/irfanmahir/Desktop/infernix-rs/benchmark_results/benchmark_comparison.png',
            dpi=150, bbox_inches='tight', facecolor='#1a1a2e', edgecolor='none')
print('Graph saved to benchmark_results/benchmark_comparison.png')
