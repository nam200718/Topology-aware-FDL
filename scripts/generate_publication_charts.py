#!/usr/bin/env python3
"""
Publication-Quality Minimal Visualizations for FedHEP Benchmarks.
Generates SVG and high-resolution PNG charts using pycairo.
"""

import os
import sys
import math
import shutil
import cairo

# Color palette: Clean, minimal, modern, colorblind-friendly
PALETTE = {
    'bg': '#FFFFFF',
    'card_bg': '#F8FAFC',
    'card_border': '#E2E8F0',
    'grid': '#F1F5F9',
    'axis': '#94A3B8',
    'text_title': '#0F172A',
    'text_sub': '#475569',
    'text_muted': '#64748B',
    'text_dark': '#1E293B',
    
    # Method colors
    'fedhep_current': '#1D4ED8',   # Vibrant Royal Blue (Primary Hero)
    'fedhep_legacy': '#EA580C',    # Warm Orange/Coral
    'fedrep': '#059669',           # Emerald Green
    'ditto': '#7C3AED',            # Purple/Violet
    'fedavg': '#64748B',           # Slate Gray
}

def hex_to_rgb(hex_code):
    h = hex_code.lstrip('#')
    return tuple(int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4))

def hex_to_rgba(hex_code, alpha=1.0):
    r, g, b = hex_to_rgb(hex_code)
    return (r, g, b, alpha)

def draw_rounded_rect(ctx, x, y, w, h, r, fill_hex=None, stroke_hex=None, line_width=1.0):
    ctx.save()
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()
    
    if fill_hex:
        ctx.set_source_rgb(*hex_to_rgb(fill_hex))
        if stroke_hex:
            ctx.fill_preserve()
        else:
            ctx.fill()
    if stroke_hex:
        ctx.set_source_rgb(*hex_to_rgb(stroke_hex))
        ctx.set_line_width(line_width)
        ctx.stroke()
    ctx.restore()

def draw_text(ctx, text, x, y, size=12, color_hex='#0F172A', bold=False, align='left'):
    ctx.save()
    ctx.select_font_face('DejaVu Sans', cairo.FONT_SLANT_NORMAL, 
                         cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)
    extents = ctx.text_extents(text)
    
    tx = x
    if align == 'center':
        tx = x - extents.width / 2.0 - extents.x_bearing
    elif align == 'right':
        tx = x - extents.width - extents.x_bearing
    else:
        tx = x - extents.x_bearing
        
    ty = y - extents.y_bearing - extents.height / 2.0
    ctx.move_to(tx, ty)
    ctx.set_source_rgb(*hex_to_rgb(color_hex))
    ctx.show_text(text)
    ctx.restore()
    return extents.width

def draw_error_bar(ctx, x, y_center, y_err, color_hex='#0F172A', cap_width=6, line_width=1.5):
    if y_err <= 0:
        return
    ctx.save()
    ctx.set_source_rgb(*hex_to_rgb(color_hex))
    ctx.set_line_width(line_width)
    
    y_top = y_center - y_err
    y_bottom = y_center + y_err
    
    # Vertical line
    ctx.move_to(x, y_top)
    ctx.line_to(x, y_bottom)
    ctx.stroke()
    
    # Top cap
    ctx.move_to(x - cap_width / 2, y_top)
    ctx.line_to(x + cap_width / 2, y_top)
    ctx.stroke()
    
    # Bottom cap
    ctx.move_to(x - cap_width / 2, y_bottom)
    ctx.line_to(x + cap_width / 2, y_bottom)
    ctx.stroke()
    ctx.restore()

# ==============================================================================
# CHART 1: 50-Client Scalability Benchmark
# ==============================================================================
def draw_chart_50clients(ctx, W, H):
    ctx.set_source_rgb(*hex_to_rgb(PALETTE['bg']))
    ctx.paint()
    
    # Header Area
    draw_text(ctx, "50-Client Scalability Benchmark: Accuracy & Worst-Decile Fairness", 50, 36, size=19, bold=True, color_hex=PALETTE['text_title'])
    draw_text(ctx, "CIFAR-100, 50 Clients, 20% Participation (10 active/round), 40 Rounds (3 Seeds: 123, 42, 7)", 50, 62, size=12, color_hex=PALETTE['text_sub'])
    
    # Global Legend
    leg_y = 88
    leg_x = 50
    ctx.set_source_rgb(*hex_to_rgb(PALETTE['text_title']))
    ctx.rectangle(leg_x, leg_y - 6, 13, 13)
    ctx.fill()
    draw_text(ctx, "Mean Personalization Accuracy", leg_x + 20, leg_y, size=11, bold=True, color_hex=PALETTE['text_title'])
    
    ctx.set_source_rgba(*hex_to_rgba(PALETTE['text_title'], 0.45))
    ctx.rectangle(leg_x + 245, leg_y - 6, 13, 13)
    ctx.fill()
    ctx.set_source_rgb(*hex_to_rgb(PALETTE['text_title']))
    ctx.set_line_width(1.2)
    ctx.rectangle(leg_x + 245, leg_y - 6, 13, 13)
    ctx.stroke()
    draw_text(ctx, "Bottom-10% Tail Fairness", leg_x + 265, leg_y, size=11, bold=True, color_hex=PALETTE['text_title'])
    
    panel_y = 115
    panel_h = 460
    panel_w = 510
    
    p1_x = 50
    p2_x = 600
    
    panels = [
        {
            'x': p1_x, 'title': 'Severe Heterogeneity (alpha = 0.1)', 
            'subtitle': 'Non-overlapping label partition skew',
            'data': [
                {'name': 'FedAvg', 'acc': 30.21, 'acc_std': 1.73, 'b10': 11.78, 'b10_std': 1.66, 'col': PALETTE['fedavg']},
                {'name': 'Ditto', 'acc': 36.90, 'acc_std': 1.33, 'b10': 13.07, 'b10_std': 1.58, 'col': PALETTE['ditto']},
                {'name': 'FedRep', 'acc': 40.71, 'acc_std': 2.18, 'b10': 16.22, 'b10_std': 2.74, 'col': PALETTE['fedrep']},
                {'name': 'FedHEP (v1)', 'acc': 35.38, 'acc_std': 2.09, 'b10': 10.82, 'b10_std': 2.87, 'col': PALETTE['fedhep_legacy']},
                {'name': 'FedHEP (v2)', 'acc': 48.11, 'acc_std': 1.33, 'b10': 23.74, 'b10_std': 1.87, 'col': PALETTE['fedhep_current']},
            ],
            'callout': '+12.7% Acc | +12.9% Fairness',
            'callout_w': 180
        },
        {
            'x': p2_x, 'title': 'Moderate Heterogeneity (alpha = 0.5)', 
            'subtitle': 'Partially overlapping client label distributions',
            'data': [
                {'name': 'FedAvg', 'acc': 35.25, 'acc_std': 1.64, 'b10': 21.61, 'b10_std': 2.84, 'col': PALETTE['fedavg']},
                {'name': 'Ditto', 'acc': 29.20, 'acc_std': 1.72, 'b10': 10.21, 'b10_std': 3.25, 'col': PALETTE['ditto']},
                {'name': 'FedRep', 'acc': 23.84, 'acc_std': 0.77, 'b10': 8.73, 'b10_std': 0.65, 'col': PALETTE['fedrep']},
                {'name': 'FedHEP (v1)', 'acc': 37.17, 'acc_std': 0.30, 'b10': 21.45, 'b10_std': 0.92, 'col': PALETTE['fedhep_legacy']},
                {'name': 'FedHEP (v2)', 'acc': 38.56, 'acc_std': 1.61, 'b10': 23.94, 'b10_std': 1.59, 'col': PALETTE['fedhep_current']},
            ],
            'callout': 'Top Accuracy & Fairness',
            'callout_w': 160
        }
    ]
    
    for panel in panels:
        px = panel['x']
        draw_rounded_rect(ctx, px, panel_y, panel_w, panel_h, 8, fill_hex=PALETTE['card_bg'], stroke_hex=PALETTE['card_border'])
        
        draw_text(ctx, panel['title'], px + 20, panel_y + 24, size=13, bold=True, color_hex=PALETTE['text_title'])
        draw_text(ctx, panel['subtitle'], px + 20, panel_y + 44, size=11, color_hex=PALETTE['text_muted'])
        
        cw = panel['callout_w']
        draw_rounded_rect(ctx, px + panel_w - cw - 20, panel_y + 16, cw, 24, 12, fill_hex='#EFF6FF', stroke_hex='#BFDBFE')
        draw_text(ctx, panel['callout'], px + panel_w - cw/2 - 20, panel_y + 28, size=10, bold=True, color_hex='#1E40AF', align='center')
        
        plot_x = px + 45
        plot_y = panel_y + 70
        plot_w = panel_w - 65
        plot_h = panel_h - 115
        
        y_max = 60.0
        
        for y_val in [0, 10, 20, 30, 40, 50, 60]:
            gy = plot_y + plot_h - (y_val / y_max) * plot_h
            ctx.set_source_rgb(*hex_to_rgb(PALETTE['grid']))
            ctx.set_line_width(1.0)
            ctx.move_to(plot_x, gy)
            ctx.line_to(plot_x + plot_w, gy)
            ctx.stroke()
            draw_text(ctx, f"{int(y_val)}%", plot_x - 8, gy, size=10, color_hex=PALETTE['text_muted'], align='right')
        
        n_methods = len(panel['data'])
        group_w = plot_w / n_methods
        bar_w = 30
        gap = 5
        
        for i, item in enumerate(panel['data']):
            gx = plot_x + i * group_w + group_w / 2
            
            # Bar 1: Mean Accuracy
            h_acc = (item['acc'] / y_max) * plot_h
            bx_acc = gx - bar_w - gap / 2
            by_acc = plot_y + plot_h - h_acc
            
            ctx.set_source_rgb(*hex_to_rgb(item['col']))
            ctx.rectangle(bx_acc, by_acc, bar_w, h_acc)
            ctx.fill()
            
            err_px_acc = (item['acc_std'] / y_max) * plot_h
            draw_error_bar(ctx, bx_acc + bar_w / 2, by_acc, err_px_acc, color_hex=PALETTE['text_dark'], cap_width=5)
            draw_text(ctx, f"{item['acc']:.1f}", bx_acc + bar_w / 2, by_acc - err_px_acc - 8, size=9, bold=True, color_hex=PALETTE['text_dark'], align='center')
            
            # Bar 2: Bottom-10% Fairness
            h_b10 = (item['b10'] / y_max) * plot_h
            bx_b10 = gx + gap / 2
            by_b10 = plot_y + plot_h - h_b10
            
            r, g, b = hex_to_rgb(item['col'])
            ctx.set_source_rgba(r, g, b, 0.45)
            ctx.rectangle(bx_b10, by_b10, bar_w, h_b10)
            ctx.fill()
            ctx.set_source_rgb(r, g, b)
            ctx.set_line_width(1.5)
            ctx.rectangle(bx_b10, by_b10, bar_w, h_b10)
            ctx.stroke()
            
            err_px_b10 = (item['b10_std'] / y_max) * plot_h
            draw_error_bar(ctx, bx_b10 + bar_w / 2, by_b10, err_px_b10, color_hex=PALETTE['text_dark'], cap_width=5)
            draw_text(ctx, f"{item['b10']:.1f}", bx_b10 + bar_w / 2, by_b10 - err_px_b10 - 8, size=9, bold=False, color_hex=PALETTE['text_sub'], align='center')
            
            draw_text(ctx, item['name'], gx, plot_y + plot_h + 18, size=10, bold=(item['name'] == 'FedHEP (v2)'), 
                      color_hex=item['col'] if item['name'] == 'FedHEP (v2)' else PALETTE['text_dark'], align='center')
            
    draw_text(ctx, "Solid bars = Mean Personalization Accuracy; Shaded bars = Bottom-10% Worst-Decile Accuracy. Error bars show +/- 1 std across 3 random seeds.", 
              50, H - 20, size=11, color_hex=PALETTE['text_muted'])

# ==============================================================================
# CHART 2: MobileNetV3 Edge Trade-Off (With Clean Error Bar Tops)
# ==============================================================================
def draw_chart_mobilenet(ctx, W, H):
    ctx.set_source_rgb(*hex_to_rgb(PALETTE['bg']))
    ctx.paint()
    
    draw_text(ctx, "MobileNetV3-Small Edge Efficiency vs. Accuracy Trade-Off", 50, 36, size=19, bold=True, color_hex=PALETTE['text_title'])
    draw_text(ctx, "Decoupled Head Specialization vs. Dual-Model Architecture on Tesla T4 Edge Profiling (CIFAR-100, 15 Clients)", 50, 62, size=12, color_hex=PALETTE['text_sub'])
    
    panel_y = 100
    panel_h = 475
    panel_w = 510
    
    p1_x = 50
    p2_x = 600
    
    # Left Panel: Hardware Latency and Memory
    draw_rounded_rect(ctx, p1_x, panel_y, panel_w, panel_h, 8, fill_hex=PALETTE['card_bg'], stroke_hex=PALETTE['card_border'])
    draw_text(ctx, "A. Edge Hardware Resource Footprint", p1_x + 20, panel_y + 24, size=13, bold=True, color_hex=PALETTE['text_title'])
    draw_text(ctx, "Batch Latency (ms) & Peak Memory (MB)", p1_x + 20, panel_y + 44, size=11, color_hex=PALETTE['text_muted'])
    
    draw_rounded_rect(ctx, p1_x + panel_w - 205, panel_y + 16, 185, 24, 12, fill_hex='#EFF6FF', stroke_hex='#BFDBFE')
    draw_text(ctx, "2.26x Faster | -47.2% VRAM", p1_x + panel_w - 112, panel_y + 28, size=10, bold=True, color_hex='#1E40AF', align='center')
    
    hw_data = [
        {'name': 'Ditto', 'lat': 35.25, 'vram': 296.44, 'col': PALETTE['ditto']},
        {'name': 'FedAvg', 'lat': 17.40, 'vram': 151.54, 'col': PALETTE['fedavg']},
        {'name': 'FedHEP (v1)', 'lat': 18.22, 'vram': 156.55, 'col': PALETTE['fedhep_legacy']},
        {'name': 'FedHEP (v2)', 'lat': 15.59, 'vram': 156.55, 'col': PALETTE['fedhep_current']},
    ]
    
    plot_x = p1_x + 55
    plot_y = panel_y + 70
    plot_w = panel_w - 75
    plot_h = panel_h - 115
    
    lat_max = 40.0
    for y_val in [0, 10, 20, 30, 40]:
        gy = plot_y + plot_h - (y_val / lat_max) * plot_h
        ctx.set_source_rgb(*hex_to_rgb(PALETTE['grid']))
        ctx.set_line_width(1.0)
        ctx.move_to(plot_x, gy)
        ctx.line_to(plot_x + plot_w, gy)
        ctx.stroke()
        draw_text(ctx, f"{int(y_val)} ms", plot_x - 8, gy, size=10, color_hex=PALETTE['text_muted'], align='right')
        
    n_hw = len(hw_data)
    group_w = plot_w / n_hw
    bar_w = 44
    
    for i, item in enumerate(hw_data):
        gx = plot_x + i * group_w + group_w / 2
        h_lat = (item['lat'] / lat_max) * plot_h
        bx = gx - bar_w / 2
        by = plot_y + plot_h - h_lat
        
        ctx.set_source_rgb(*hex_to_rgb(item['col']))
        ctx.rectangle(bx, by, bar_w, h_lat)
        ctx.fill()
        
        draw_text(ctx, f"{item['lat']:.1f}ms", gx, by - 8, size=10, bold=True, color_hex=PALETTE['text_dark'], align='center')
        
        draw_rounded_rect(ctx, gx - 32, by + 12, 64, 18, 9, fill_hex='#FFFFFF', stroke_hex=item['col'])
        draw_text(ctx, f"{int(item['vram'])}MB", gx, by + 21, size=9, bold=True, color_hex=item['col'], align='center')
        
        draw_text(ctx, item['name'], gx, plot_y + plot_h + 18, size=10, bold=(item['name'] == 'FedHEP (v2)'),
                  color_hex=item['col'] if item['name'] == 'FedHEP (v2)' else PALETTE['text_dark'], align='center')
        
    # Right Panel: Accuracy
    draw_rounded_rect(ctx, p2_x, panel_y, panel_w, panel_h, 8, fill_hex=PALETTE['card_bg'], stroke_hex=PALETTE['card_border'])
    draw_text(ctx, "B. Personalization Accuracy", p2_x + 20, panel_y + 24, size=13, bold=True, color_hex=PALETTE['text_title'])
    draw_text(ctx, "Extreme Skew vs. Moderate Skew on Edge", p2_x + 20, panel_y + 44, size=11, color_hex=PALETTE['text_muted'])
    
    draw_rounded_rect(ctx, p2_x + panel_w - 200, panel_y + 16, 180, 24, 12, fill_hex='#ECFDF5', stroke_hex='#A7F3D0')
    draw_text(ctx, "Avoids Legacy Collapse", p2_x + panel_w - 110, panel_y + 28, size=10, bold=True, color_hex='#065F46', align='center')
    
    # Legend for Right Panel
    leg_y2 = panel_y + 56
    ctx.set_source_rgb(*hex_to_rgb(PALETTE['text_title']))
    ctx.rectangle(p2_x + panel_w - 210, leg_y2, 10, 10)
    ctx.fill()
    draw_text(ctx, "Extreme (a=0.05)", p2_x + panel_w - 195, leg_y2 + 5, size=9, bold=True, color_hex=PALETTE['text_title'])
    
    ctx.set_source_rgba(*hex_to_rgba(PALETTE['text_title'], 0.45))
    ctx.rectangle(p2_x + panel_w - 95, leg_y2, 10, 10)
    ctx.fill()
    ctx.set_source_rgb(*hex_to_rgb(PALETTE['text_title']))
    ctx.set_line_width(1)
    ctx.rectangle(p2_x + panel_w - 95, leg_y2, 10, 10)
    ctx.stroke()
    draw_text(ctx, "Mod (a=0.5)", p2_x + panel_w - 80, leg_y2 + 5, size=9, bold=True, color_hex=PALETTE['text_title'])
    
    acc_data = [
        {'name': 'FedAvg', 'ext': 8.36, 'ext_std': 0.31, 'mod': 11.03, 'mod_std': 0.68, 'col': PALETTE['fedavg']},
        {'name': 'Ditto', 'ext': 31.95, 'ext_std': 1.45, 'mod': 10.58, 'mod_std': 0.30, 'col': PALETTE['ditto']},
        {'name': 'FedHEP (v1)', 'ext': 8.35, 'ext_std': 4.74, 'mod': 2.04, 'mod_std': 1.37, 'col': PALETTE['fedhep_legacy']},
        {'name': 'FedHEP (v2)', 'ext': 22.60, 'ext_std': 13.33, 'mod': 7.40, 'mod_std': 2.36, 'col': PALETTE['fedhep_current']},
    ]
    
    plot2_x = p2_x + 55
    plot2_y = panel_y + 70
    plot2_w = panel_w - 75
    plot2_h = panel_h - 115
    
    acc_max = 44.0  # Room for top cap
    for y_val in [0, 10, 20, 30, 40]:
        gy = plot2_y + plot2_h - (y_val / acc_max) * plot2_h
        ctx.set_source_rgb(*hex_to_rgb(PALETTE['grid']))
        ctx.set_line_width(1.0)
        ctx.move_to(plot2_x, gy)
        ctx.line_to(plot2_x + plot2_w, gy)
        ctx.stroke()
        draw_text(ctx, f"{int(y_val)}%", plot2_x - 8, gy, size=10, color_hex=PALETTE['text_muted'], align='right')
        
    n_acc = len(acc_data)
    group2_w = plot2_w / n_acc
    sub_w = 30
    sub_gap = 5
    
    for i, item in enumerate(acc_data):
        gx = plot2_x + i * group2_w + group2_w / 2
        
        # Extreme Bar (solid)
        h_ext = (item['ext'] / acc_max) * plot2_h
        bx_ext = gx - sub_w - sub_gap / 2
        by_ext = plot2_y + plot2_h - h_ext
        
        ctx.set_source_rgb(*hex_to_rgb(item['col']))
        ctx.rectangle(bx_ext, by_ext, sub_w, h_ext)
        ctx.fill()
        
        err_ext = (item['ext_std'] / acc_max) * plot2_h
        draw_error_bar(ctx, bx_ext + sub_w / 2, by_ext, err_ext, color_hex=PALETTE['text_dark'], cap_width=5)
        # Position label above error bar top cap
        draw_text(ctx, f"{item['ext']:.1f}", bx_ext + sub_w / 2, by_ext - err_ext - 8, size=9, bold=True, color_hex=PALETTE['text_dark'], align='center')
        
        # Moderate Bar (shaded)
        h_mod = (item['mod'] / acc_max) * plot2_h
        bx_mod = gx + sub_gap / 2
        by_mod = plot2_y + plot2_h - h_mod
        
        r, g, b = hex_to_rgb(item['col'])
        ctx.set_source_rgba(r, g, b, 0.45)
        ctx.rectangle(bx_mod, by_mod, sub_w, h_mod)
        ctx.fill()
        ctx.set_source_rgb(r, g, b)
        ctx.set_line_width(1.5)
        ctx.rectangle(bx_mod, by_mod, sub_w, h_mod)
        ctx.stroke()
        
        err_mod = (item['mod_std'] / acc_max) * plot2_h
        draw_error_bar(ctx, bx_mod + sub_w / 2, by_mod, err_mod, color_hex=PALETTE['text_dark'], cap_width=5)
        # Position label above error bar top cap
        draw_text(ctx, f"{item['mod']:.1f}", bx_mod + sub_w / 2, by_mod - err_mod - 8, size=9, color_hex=PALETTE['text_sub'], align='center')
        
        draw_text(ctx, item['name'], gx, plot2_y + plot2_h + 18, size=10, bold=(item['name'] == 'FedHEP (v2)'),
                  color_hex=item['col'] if item['name'] == 'FedHEP (v2)' else PALETTE['text_dark'], align='center')
        
    draw_text(ctx, "Left: Latency measured per batch; VRAM labels indicate peak memory. Right: Solid = Extreme skew (alpha=0.05); Shaded = Moderate skew (alpha=0.5).", 
              50, H - 20, size=11, color_hex=PALETTE['text_muted'])

# ==============================================================================
# CHART 3: CIFAR-100 ResNet-9 Topological Component Ablation
# ==============================================================================
def draw_chart_ablation(ctx, W, H):
    ctx.set_source_rgb(*hex_to_rgb(PALETTE['bg']))
    ctx.paint()
    
    draw_text(ctx, "Topological Formulation Ablation: Legacy Thresholding vs. Continuous Binomial", 50, 36, size=19, bold=True, color_hex=PALETTE['text_title'])
    draw_text(ctx, "CIFAR-100 ResNet-9, 50 Communication Rounds across 3 Heterogeneity Regimes (3 Seeds: 123, 42, 7)", 50, 62, size=12, color_hex=PALETTE['text_sub'])
    
    panel_y = 100
    panel_h = 475
    panel_w = 510
    
    p1_x = 50
    p2_x = 600
    
    # Left: Moderate Heterogeneity (alpha=0.5)
    draw_rounded_rect(ctx, p1_x, panel_y, panel_w, panel_h, 8, fill_hex=PALETTE['card_bg'], stroke_hex=PALETTE['card_border'])
    draw_text(ctx, "A. Moderate Heterogeneity (alpha = 0.5)", p1_x + 20, panel_y + 24, size=13, bold=True, color_hex=PALETTE['text_title'])
    draw_text(ctx, "Overlapping Label Distributions (+3.3% Gain over Legacy)", p1_x + 20, panel_y + 44, size=11, color_hex=PALETTE['text_muted'])
    
    # Right: Severe Heterogeneity (alpha=0.1)
    draw_rounded_rect(ctx, p2_x, panel_y, panel_w, panel_h, 8, fill_hex=PALETTE['card_bg'], stroke_hex=PALETTE['card_border'])
    draw_text(ctx, "B. Severe Heterogeneity (alpha = 0.1)", p2_x + 20, panel_y + 24, size=13, bold=True, color_hex=PALETTE['text_title'])
    draw_text(ctx, "Dominant Skew: Continuous Formulation Retains Peak Accuracy", p2_x + 20, panel_y + 44, size=11, color_hex=PALETTE['text_muted'])
    
    ablations_mod = [
        {'name': 'topo_legacy', 'acc': 50.78, 'std': 1.04, 'b10': 44.11, 'is_leg': True},
        {'name': 'topo_no_aclm', 'acc': 53.17, 'std': 0.52, 'b10': 45.75, 'is_leg': False},
        {'name': 'topo_oracle_k3', 'acc': 53.53, 'std': 0.35, 'b10': 47.47, 'is_leg': False},
        {'name': 'topo_no_parent', 'acc': 53.60, 'std': 0.12, 'b10': 47.18, 'is_leg': False},
        {'name': 'topo_k1 (Binomial)', 'acc': 54.11, 'std': 1.06, 'b10': 48.45, 'is_leg': False},
    ]
    
    ablations_sev = [
        {'name': 'topo_legacy', 'acc': 65.92, 'std': 1.70, 'b10': 52.65, 'is_leg': True},
        {'name': 'topo_oracle_k3', 'acc': 66.61, 'std': 0.86, 'b10': 53.76, 'is_leg': False},
        {'name': 'topo_no_aclm', 'acc': 66.90, 'std': 0.83, 'b10': 53.53, 'is_leg': False},
        {'name': 'topo_k1 (Binomial)', 'acc': 67.37, 'std': 0.59, 'b10': 53.60, 'is_leg': False},
        {'name': 'topo_no_parent', 'acc': 67.57, 'std': 0.61, 'b10': 53.34, 'is_leg': False},
    ]
    
    plot_x = p1_x + 55
    plot_y = panel_y + 70
    plot_w = panel_w - 75
    plot_h = panel_h - 115
    
    y_min_a, y_max_a = 40.0, 58.0
    for y_val in [40, 45, 50, 55]:
        gy = plot_y + plot_h - ((y_val - y_min_a) / (y_max_a - y_min_a)) * plot_h
        ctx.set_source_rgb(*hex_to_rgb(PALETTE['grid']))
        ctx.set_line_width(1.0)
        ctx.move_to(plot_x, gy)
        ctx.line_to(plot_x + plot_w, gy)
        ctx.stroke()
        draw_text(ctx, f"{int(y_val)}%", plot_x - 8, gy, size=10, color_hex=PALETTE['text_muted'], align='right')
        
    n_a = len(ablations_mod)
    bar_w_a = 55
    group_w_a = plot_w / n_a
    
    for i, item in enumerate(ablations_mod):
        gx = plot_x + i * group_w_a + group_w_a / 2
        h_val = ((item['acc'] - y_min_a) / (y_max_a - y_min_a)) * plot_h
        bx = gx - bar_w_a / 2
        by = plot_y + plot_h - h_val
        
        col = PALETTE['fedhep_legacy'] if item['is_leg'] else ('#1D4ED8' if 'Binomial' in item['name'] else '#3B82F6')
        ctx.set_source_rgb(*hex_to_rgb(col))
        ctx.rectangle(bx, by, bar_w_a, h_val)
        ctx.fill()
        
        err_px = (item['std'] / (y_max_a - y_min_a)) * plot_h
        draw_error_bar(ctx, gx, by, err_px, color_hex=PALETTE['text_dark'], cap_width=6)
        draw_text(ctx, f"{item['acc']:.2f}%", gx, by - err_px - 8, size=10, bold=True, color_hex=PALETTE['text_dark'], align='center')
        
        lbl = item['name'].replace('topo_', '').replace(' (Binomial)', '\n(Binomial)')
        lines = lbl.split('\n')
        for li, line in enumerate(lines):
            draw_text(ctx, line, gx, plot_y + plot_h + 16 + li * 12, size=9, bold=(col == '#1D4ED8'), 
                      color_hex=col if (col == '#1D4ED8' or item['is_leg']) else PALETTE['text_dark'], align='center')
            
    plot2_x = p2_x + 55
    plot2_y = panel_y + 70
    plot2_w = panel_w - 75
    plot2_h = panel_h - 115
    
    y_min_b, y_max_b = 60.0, 72.0
    for y_val in [60, 63, 66, 69, 72]:
        gy = plot2_y + plot2_h - ((y_val - y_min_b) / (y_max_b - y_min_b)) * plot2_h
        ctx.set_source_rgb(*hex_to_rgb(PALETTE['grid']))
        ctx.set_line_width(1.0)
        ctx.move_to(plot2_x, gy)
        ctx.line_to(plot2_x + plot2_w, gy)
        ctx.stroke()
        draw_text(ctx, f"{int(y_val)}%", plot2_x - 8, gy, size=10, color_hex=PALETTE['text_muted'], align='right')
        
    n_b = len(ablations_sev)
    group_w_b = plot2_w / n_b
    
    for i, item in enumerate(ablations_sev):
        gx = plot2_x + i * group_w_b + group_w_b / 2
        h_val = ((item['acc'] - y_min_b) / (y_max_b - y_min_b)) * plot2_h
        bx = gx - bar_w_a / 2
        by = plot2_y + plot2_h - h_val
        
        col = PALETTE['fedhep_legacy'] if item['is_leg'] else ('#1D4ED8' if 'Binomial' in item['name'] else '#3B82F6')
        ctx.set_source_rgb(*hex_to_rgb(col))
        ctx.rectangle(bx, by, bar_w_a, h_val)
        ctx.fill()
        
        err_px = (item['std'] / (y_max_b - y_min_b)) * plot2_h
        draw_error_bar(ctx, gx, by, err_px, color_hex=PALETTE['text_dark'], cap_width=6)
        draw_text(ctx, f"{item['acc']:.2f}%", gx, by - err_px - 8, size=10, bold=True, color_hex=PALETTE['text_dark'], align='center')
        
        lbl = item['name'].replace('topo_', '').replace(' (Binomial)', '\n(Binomial)')
        lines = lbl.split('\n')
        for li, line in enumerate(lines):
            draw_text(ctx, line, gx, plot2_y + plot2_h + 16 + li * 12, size=9, bold=(col == '#1D4ED8'), 
                      color_hex=col if (col == '#1D4ED8' or item['is_leg']) else PALETTE['text_dark'], align='center')
            
    draw_text(ctx, "Orange = Legacy piecewise step gating; Blue = Modernized continuous formulations. Error bars show +/- 1 std across seeds 123, 42, 7.", 
              50, H - 20, size=11, color_hex=PALETTE['text_muted'])

# ==============================================================================
# MAIN RENDERER
# ==============================================================================
def render_all():
    output_dir = "/home/khanh/Topology-aware-FDL/outputs/plots"
    artifact_dir = "/home/khanh/.gemini/antigravity/brain/9a3a09db-6c2f-49f3-921f-13631116a858"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(artifact_dir, exist_ok=True)
    
    charts = [
        ("chart1_scalability_50clients", draw_chart_50clients, 1160, 640),
        ("chart2_mobilenet_edge_efficiency", draw_chart_mobilenet, 1160, 640),
        ("chart3_resnet9_ablation_comparison", draw_chart_ablation, 1160, 640)
    ]
    
    for name, draw_fn, W, H in charts:
        png_path = os.path.join(output_dir, f"{name}.png")
        svg_path = os.path.join(output_dir, f"{name}.svg")
        
        scale = 2.0
        img = cairo.ImageSurface(cairo.FORMAT_ARGB32, int(W * scale), int(H * scale))
        ctx_png = cairo.Context(img)
        ctx_png.scale(scale, scale)
        draw_fn(ctx_png, W, H)
        img.write_to_png(png_path)
        
        svg = cairo.SVGSurface(svg_path, W, H)
        ctx_svg = cairo.Context(svg)
        draw_fn(ctx_svg, W, H)
        svg.finish()
        
        shutil.copy(png_path, os.path.join(artifact_dir, f"{name}.png"))
        shutil.copy(svg_path, os.path.join(artifact_dir, f"{name}.svg"))
        print(f"Generated: {name}.png and {name}.svg")
        
    print("\nRendered 3 minimal publication charts successfully!")

if __name__ == "__main__":
    render_all()
