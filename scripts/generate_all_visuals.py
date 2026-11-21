#!/usr/bin/env python3
"""
Generate complete visual suite for all experimental data in reference style:
1. 50-Client Scalability Benchmark (Severe & Moderate, Closed & Open)
2. MobileNetV3 Edge Benchmarks (Extreme & Moderate Accuracy + Latency/VRAM)
3. CIFAR-100 ResNet-9 Topological Ablation (Moderate, Severe, Extreme)
4. Edge Hardware Profiling (Latency Breakdown & Memory Scaling across Batch Sizes)
5. Comprehensive Master Dashboard combining all four panels into a single publication visual.
"""

import os
import shutil
import cairo

W = 1024
H = 651

COLORS_5 = [
    '#4C4C4C',  # Dark Gray
    '#3E72D1',  # Blue
    '#D46241',  # Coral
    '#49AA7B',  # Sea Green
    '#D69C31',  # Mustard/Gold
]

def hex_to_rgb(hex_code):
    h = hex_code.lstrip('#')
    return tuple(int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4))

def draw_text(ctx, text, x, y, size=11, bold=False, color_hex='#1F2937', align='left'):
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

def draw_rotated_text(ctx, text, x, y, size=11, color_hex='#4B5563'):
    ctx.save()
    ctx.select_font_face('DejaVu Sans', cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)
    extents = ctx.text_extents(text)
    
    ctx.translate(x, y)
    ctx.rotate(-1.5707963)
    ctx.move_to(-extents.width / 2.0 - extents.x_bearing, -extents.height / 2.0 - extents.y_bearing)
    ctx.set_source_rgb(*hex_to_rgb(color_hex))
    ctx.show_text(text)
    ctx.restore()

# ==============================================================================
# CHART 4: HARDWARE PROFILING
# ==============================================================================
def draw_hardware_chart(ctx):
    ctx.set_source_rgb(1.0, 1.0, 1.0)
    ctx.paint()
    
    draw_text(ctx, "Edge Hardware Profiling · Training Latency & VRAM Scaling (Tesla T4)", 
              x=16, y=36, size=12.5, bold=True, color_hex='#111827')
    
    legend = [
        ('FedAvg', '#4C4C4C', 600, 24),
        ('Ditto', '#D46241', 720, 24),
        ('FedHEP (Ours)', '#D69C31', 840, 24),
    ]
    for label, col, lx, ly in legend:
        ctx.set_source_rgb(*hex_to_rgb(col))
        ctx.rectangle(lx, ly - 5, 14, 9)
        ctx.fill()
        draw_text(ctx, label, lx + 20, ly, size=10, color_hex='#374151')
        
    plot_x = 65
    plot_w = 930
    
    # Top: Latency
    sub1_y = 100
    sub1_h = 175
    draw_text(ctx, "Per-Batch Latency Breakdown (Forward + Backward + Optimizer)", x=60, y=sub1_y - 12, size=13, bold=True, color_hex='#111827')
    draw_rotated_text(ctx, "Latency per batch (ms)", x=22, y=sub1_y + sub1_h / 2, size=11, color_hex='#374151')
    
    y_max_1 = 20.0
    for tick in [0, 5, 10, 15, 20]:
        ty = sub1_y + sub1_h - (tick / y_max_1) * sub1_h
        ctx.set_source_rgb(0.92, 0.93, 0.94)
        ctx.set_line_width(0.8)
        ctx.move_to(plot_x, ty)
        ctx.line_to(plot_x + plot_w, ty)
        ctx.stroke()
        draw_text(ctx, str(tick), plot_x - 8, ty, size=10, color_hex='#6B7280', align='right')
        
    ctx.set_source_rgb(0.8, 0.82, 0.85)
    ctx.set_line_width(1.0)
    ctx.move_to(plot_x, sub1_y + sub1_h)
    ctx.line_to(plot_x + plot_w, sub1_y + sub1_h)
    ctx.stroke()
    
    lat_cats = ["Forward Pass", "Backward Pass", "Total Step Latency"]
    lat_data = [
        [2.22, 4.98, 2.03],
        [6.50, 10.94, 3.98],
        [9.25, 16.81, 6.45],
    ]
    hw_colors = ['#4C4C4C', '#D46241', '#D69C31']
    
    n_cats = len(lat_cats)
    cat_stride = plot_w / n_cats
    bar_w = 36
    bar_gap = 4.0
    total_group_w = 3 * bar_w + 2 * bar_gap
    
    for c_idx, vals in enumerate(lat_data):
        group_center = plot_x + c_idx * cat_stride + cat_stride / 2
        group_left = group_center - total_group_w / 2
        
        for m_idx, val in enumerate(vals):
            bx = group_left + m_idx * (bar_w + bar_gap)
            bh = (val / y_max_1) * sub1_h
            by = sub1_y + sub1_h - bh
            
            ctx.set_source_rgb(*hex_to_rgb(hw_colors[m_idx]))
            ctx.rectangle(bx, by, bar_w, bh)
            ctx.fill()
            
            draw_text(ctx, f"{val:.2f}ms", bx + bar_w / 2, by - 6, size=9.5, color_hex='#4B5563', align='center')
            
        ctx.set_source_rgb(0.75, 0.78, 0.82)
        ctx.set_line_width(1.0)
        ctx.move_to(group_center, sub1_y + sub1_h)
        ctx.line_to(group_center, sub1_y + sub1_h + 4)
        ctx.stroke()
        
        draw_text(ctx, lat_cats[c_idx], group_center, sub1_y + sub1_h + 16, size=11, bold=True, color_hex='#374151', align='center')

    # Bottom: Peak VRAM
    sub2_y = 350
    sub2_h = 175
    draw_text(ctx, "Peak GPU VRAM Scaling across Batch Sizes (ResNet-9)", x=60, y=sub2_y - 12, size=13, bold=True, color_hex='#111827')
    draw_rotated_text(ctx, "Peak VRAM (MB)", x=22, y=sub2_y + sub2_h / 2, size=11, color_hex='#374151')
    
    y_max_2 = 900.0
    for tick in [0, 200, 400, 600, 800]:
        ty = sub2_y + sub2_h - (tick / y_max_2) * sub2_h
        ctx.set_source_rgb(0.92, 0.93, 0.94)
        ctx.set_line_width(0.8)
        ctx.move_to(plot_x, ty)
        ctx.line_to(plot_x + plot_w, ty)
        ctx.stroke()
        draw_text(ctx, str(tick), plot_x - 8, ty, size=10, color_hex='#6B7280', align='right')
        
    ctx.set_source_rgb(0.8, 0.82, 0.85)
    ctx.set_line_width(1.0)
    ctx.move_to(plot_x, sub2_y + sub2_h)
    ctx.line_to(plot_x + plot_w, sub2_y + sub2_h)
    ctx.stroke()
    
    batch_cats = ["Batch Size = 16", "Batch Size = 32", "Batch Size = 64", "Batch Size = 128"]
    mem_data = [
        [60.6, 121.2, 63.0],
        [108.6, 217.2, 113.4],
        [204.6, 409.2, 214.2],
        [396.6, 793.2, 415.8],
    ]
    
    n_b = len(batch_cats)
    b_stride = plot_w / n_b
    bar_w2 = 28
    bar_gap2 = 3.0
    total_group_w2 = 3 * bar_w2 + 2 * bar_gap2
    
    for c_idx, vals in enumerate(mem_data):
        group_center = plot_x + c_idx * b_stride + b_stride / 2
        group_left = group_center - total_group_w2 / 2
        
        for m_idx, val in enumerate(vals):
            bx = group_left + m_idx * (bar_w2 + bar_gap2)
            bh = (val / y_max_2) * sub2_h
            by = sub2_y + sub2_h - bh
            
            ctx.set_source_rgb(*hex_to_rgb(hw_colors[m_idx]))
            ctx.rectangle(bx, by, bar_w2, bh)
            ctx.fill()
            
            draw_text(ctx, f"{int(val)}MB", bx + bar_w2 / 2, by - 6, size=9.0, color_hex='#4B5563', align='center')
            
        ctx.set_source_rgb(0.75, 0.78, 0.82)
        ctx.set_line_width(1.0)
        ctx.move_to(group_center, sub2_y + sub2_h)
        ctx.line_to(group_center, sub2_y + sub2_h + 4)
        ctx.stroke()
        
        draw_text(ctx, batch_cats[c_idx], group_center, sub2_y + sub2_h + 18, size=11, bold=True, color_hex='#374151', align='center')

# ==============================================================================
# MASTER DASHBOARD (1600 x 1260 with Clean Multi-Line Section Headers)
# ==============================================================================
def draw_master_dashboard():
    MW = 1600
    MH = 1260
    plots_dir = "/home/khanh/Topology-aware-FDL/outputs/plots"
    art_dir = "/home/khanh/.gemini/antigravity/brain/9a3a09db-6c2f-49f3-921f-13631116a858"
    
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, MW * 2, MH * 2)
    ctx = cairo.Context(surface)
    ctx.scale(2.0, 2.0)
    
    ctx.set_source_rgb(1.0, 1.0, 1.0)
    ctx.paint()
    
    # Master Header
    draw_text(ctx, "FedHEP Modernization Suite · Complete Experimental Data Dashboard", 
              x=35, y=36, size=18, bold=True, color_hex='#0F172A')
    draw_text(ctx, "Comprehensive empirical validation across 50-client scalability, MobileNetV3 edge profiling, ResNet-9 ablations, and hardware memory scaling.", 
              x=35, y=60, size=11.5, color_hex='#64748B')
    
    # Dividers
    ctx.set_source_rgb(0.90, 0.92, 0.94)
    ctx.set_line_width(1.0)
    ctx.move_to(35, 655)
    ctx.line_to(MW - 35, 655)
    ctx.stroke()
    ctx.move_to(MW / 2, 85)
    ctx.line_to(MW / 2, MH - 35)
    ctx.stroke()
    
    hw_colors = ['#4C4C4C', '#D46241', '#D69C31']
    
    # ==========================
    # Q1: 50-Client Scalability
    # ==========================
    q1_x, q1_y, q1_w = 40, 90, 710
    draw_text(ctx, "1. 50-Client Scalability Benchmark (N=50, Cp=0.20, 40 Rounds)", q1_x, q1_y + 12, size=12.5, bold=True, color_hex='#1E293B')
    
    # Legend on line y+30
    m_leg = [('FedAvg', '#4C4C4C'), ('FedRep', '#3E72D1'), ('Ditto', '#D46241'), ('Legacy v1', '#49AA7B'), ('Ours v2', '#D69C31')]
    for li, (ln, lc) in enumerate(m_leg):
        ctx.set_source_rgb(*hex_to_rgb(lc))
        ctx.rectangle(q1_x + li * 95, q1_y + 26, 12, 8)
        ctx.fill()
        draw_text(ctx, ln, q1_x + 16 + li * 95, q1_y + 30, size=9.0, color_hex='#475569')
        
    p1_x = q1_x + 40
    p1_y = q1_y + 60
    p1_w = q1_w - 55
    p1_h = 180
    
    draw_text(ctx, "Mean Personalization Accuracy (%)", p1_x, p1_y - 8, size=10.0, bold=True, color_hex='#334151')
    for t in [0, 20, 40, 60]:
        ty = p1_y + p1_h - (t / 60.0) * p1_h
        ctx.set_source_rgb(0.92, 0.93, 0.94)
        ctx.set_line_width(0.7)
        ctx.move_to(p1_x, ty)
        ctx.line_to(p1_x + p1_w, ty)
        ctx.stroke()
        draw_text(ctx, str(t), p1_x - 6, ty, size=8.5, color_hex='#64748B', align='right')
        
    ctx.set_source_rgb(0.8, 0.82, 0.85)
    ctx.set_line_width(1.0)
    ctx.move_to(p1_x, p1_y + p1_h)
    ctx.line_to(p1_x + p1_w, p1_y + p1_h)
    ctx.stroke()
    
    q1_cats = ["Severe Closed", "Severe Open", "Mod Closed", "Mod Open"]
    q1_acc = [
        [30.2, 40.7, 36.9, 35.4, 48.1],
        [15.8, 40.7, 36.9, 27.5, 43.5],
        [35.3, 23.8, 29.2, 37.2, 38.6],
        [30.9, 23.8, 29.2, 33.8, 36.5]
    ]
    q1_b10 = [
        [11.8, 16.2, 13.1, 10.8, 23.7],
        [4.6, 16.2, 13.1, 4.8, 15.2],
        [21.6, 8.7, 10.2, 21.5, 23.9],
        [16.3, 8.7, 10.2, 20.3, 21.9]
    ]
    
    stride = p1_w / len(q1_cats)
    bw = 20
    bg = 1.5
    gw = 5 * bw + 4 * bg
    
    for c_idx, vals in enumerate(q1_acc):
        gc = p1_x + c_idx * stride + stride / 2
        gl = gc - gw / 2
        for m_idx, v in enumerate(vals):
            bx = gl + m_idx * (bw + bg)
            bh = (v / 60.0) * p1_h
            by = p1_y + p1_h - bh
            ctx.set_source_rgb(*hex_to_rgb(COLORS_5[m_idx]))
            ctx.rectangle(bx, by, bw, bh)
            ctx.fill()
            draw_text(ctx, f"{v:.1f}", bx + bw/2, by - 4, size=8.0, color_hex='#475569', align='center')
            
    p2_y = p1_y + p1_h + 40
    p2_h = 180
    draw_text(ctx, "Bottom-10% Worst-Decile Tail Fairness (%)", p1_x, p2_y - 8, size=10.0, bold=True, color_hex='#334151')
    for t in [0, 10, 20, 30]:
        ty = p2_y + p2_h - (t / 30.0) * p2_h
        ctx.set_source_rgb(0.92, 0.93, 0.94)
        ctx.set_line_width(0.7)
        ctx.move_to(p1_x, ty)
        ctx.line_to(p1_x + p1_w, ty)
        ctx.stroke()
        draw_text(ctx, str(t), p1_x - 6, ty, size=8.5, color_hex='#64748B', align='right')
        
    ctx.set_source_rgb(0.8, 0.82, 0.85)
    ctx.set_line_width(1.0)
    ctx.move_to(p1_x, p2_y + p2_h)
    ctx.line_to(p1_x + p1_w, p2_y + p2_h)
    ctx.stroke()
    
    for c_idx, vals in enumerate(q1_b10):
        gc = p1_x + c_idx * stride + stride / 2
        gl = gc - gw / 2
        for m_idx, v in enumerate(vals):
            bx = gl + m_idx * (bw + bg)
            bh = (v / 30.0) * p2_h
            by = p2_y + p2_h - bh
            ctx.set_source_rgb(*hex_to_rgb(COLORS_5[m_idx]))
            ctx.rectangle(bx, by, bw, bh)
            ctx.fill()
            draw_text(ctx, f"{v:.1f}", bx + bw/2, by - 4, size=8.0, color_hex='#475569', align='center')
        draw_text(ctx, q1_cats[c_idx], gc, p2_y + p2_h + 16, size=9.5, bold=True, color_hex='#334151', align='center')

    # ==========================
    # Q2: MobileNetV3 Edge Benchmarks
    # ==========================
    q2_x, q2_y, q2_w = MW / 2 + 40, 90, 710
    draw_text(ctx, "2. MobileNetV3 Edge Deployment (Tesla T4 Profiling)", q2_x, q2_y + 12, size=12.5, bold=True, color_hex='#1E293B')
    
    m_leg2 = [('FedAvg', '#4C4C4C'), ('Ditto', '#D46241'), ('Legacy v1', '#49AA7B'), ('Ours v2', '#D69C31')]
    for li, (ln, lc) in enumerate(m_leg2):
        ctx.set_source_rgb(*hex_to_rgb(lc))
        ctx.rectangle(q2_x + li * 95, q2_y + 26, 12, 8)
        ctx.fill()
        draw_text(ctx, ln, q2_x + 16 + li * 95, q2_y + 30, size=9.0, color_hex='#475569')
        
    p2_x1 = q2_x + 40
    p2_w1 = q2_w - 55
    
    draw_text(ctx, "Accuracy under Extreme (a=0.05) & Moderate (a=0.5) Skew", p2_x1, p1_y - 8, size=10.0, bold=True, color_hex='#334151')
    for t in [0, 10, 20, 30, 40]:
        ty = p1_y + p1_h - (t / 40.0) * p1_h
        ctx.set_source_rgb(0.92, 0.93, 0.94)
        ctx.set_line_width(0.7)
        ctx.move_to(p2_x1, ty)
        ctx.line_to(p2_x1 + p2_w1, ty)
        ctx.stroke()
        draw_text(ctx, f"{t}%", p2_x1 - 6, ty, size=8.5, color_hex='#64748B', align='right')
        
    ctx.set_source_rgb(0.8, 0.82, 0.85)
    ctx.set_line_width(1.0)
    ctx.move_to(p2_x1, p1_y + p1_h)
    ctx.line_to(p2_x1 + p2_w1, p1_y + p1_h)
    ctx.stroke()
    
    q2_cats = ["Extreme Skew (a=0.05)", "Moderate Skew (a=0.5)"]
    q2_acc = [
        [8.4, 31.9, 8.4, 22.6],
        [11.0, 10.6, 2.0, 7.4],
    ]
    q2_colors = ['#4C4C4C', '#D46241', '#49AA7B', '#D69C31']
    stride2 = p2_w1 / len(q2_cats)
    bw2 = 32
    bg2 = 3.0
    gw2 = 4 * bw2 + 3 * bg2
    
    for c_idx, vals in enumerate(q2_acc):
        gc = p2_x1 + c_idx * stride2 + stride2 / 2
        gl = gc - gw2 / 2
        for m_idx, v in enumerate(vals):
            bx = gl + m_idx * (bw2 + bg2)
            bh = (v / 40.0) * p1_h
            by = p1_y + p1_h - bh
            ctx.set_source_rgb(*hex_to_rgb(q2_colors[m_idx]))
            ctx.rectangle(bx, by, bw2, bh)
            ctx.fill()
            draw_text(ctx, f"{v:.1f}", bx + bw2/2, by - 4, size=8.5, color_hex='#475569', align='center')
        draw_text(ctx, q2_cats[c_idx], gc, p1_y + p1_h + 16, size=9.5, bold=True, color_hex='#334151', align='center')
        
    draw_text(ctx, "Training Latency (ms/batch) & Peak VRAM (MB) on Tesla T4", p2_x1, p2_y - 8, size=10.0, bold=True, color_hex='#334151')
    for t in [0, 10, 20, 30, 40]:
        ty = p2_y + p2_h - (t / 40.0) * p2_h
        ctx.set_source_rgb(0.92, 0.93, 0.94)
        ctx.set_line_width(0.7)
        ctx.move_to(p2_x1, ty)
        ctx.line_to(p2_x1 + p2_w1, ty)
        ctx.stroke()
        draw_text(ctx, f"{t}ms", p2_x1 - 6, ty, size=8.5, color_hex='#64748B', align='right')
        
    ctx.set_source_rgb(0.8, 0.82, 0.85)
    ctx.set_line_width(1.0)
    ctx.move_to(p2_x1, p2_y + p2_h)
    ctx.line_to(p2_x1 + p2_w1, p2_y + p2_h)
    ctx.stroke()
    
    q2_hw = [
        {'name': 'Ditto', 'lat': 35.3, 'vram': 296, 'col': '#D46241'},
        {'name': 'FedAvg', 'lat': 17.4, 'vram': 152, 'col': '#4C4C4C'},
        {'name': 'Legacy v1', 'lat': 18.2, 'vram': 157, 'col': '#49AA7B'},
        {'name': 'Ours v2', 'lat': 15.6, 'vram': 157, 'col': '#D69C31'},
    ]
    hw_stride = p2_w1 / len(q2_hw)
    for h_idx, item in enumerate(q2_hw):
        hc = p2_x1 + h_idx * hw_stride + hw_stride / 2
        h_lat = (item['lat'] / 40.0) * p2_h
        h_bx = hc - 26
        h_by = p2_y + p2_h - h_lat
        ctx.set_source_rgb(*hex_to_rgb(item['col']))
        ctx.rectangle(h_bx, h_by, 52, h_lat)
        ctx.fill()
        draw_text(ctx, f"{item['lat']}ms", hc, h_by - 4, size=9.0, bold=True, color_hex='#334151', align='center')
        draw_text(ctx, f"{item['vram']}MB", hc, h_by + 16, size=8.5, bold=True, color_hex='#FFFFFF', align='center')
        draw_text(ctx, item['name'], hc, p2_y + p2_h + 16, size=9.5, bold=True, color_hex='#334151', align='center')

    # ==========================
    # Q3: ResNet-9 Topological Ablations
    # ==========================
    q3_x, q3_y, q3_w = 40, 680, 710
    draw_text(ctx, "3. CIFAR-100 ResNet-9 Topological Formulation Ablations", q3_x, q3_y + 12, size=12.5, bold=True, color_hex='#1E293B')
    
    m_leg3 = [('topo_legacy', '#4C4C4C'), ('no_aclm', '#3E72D1'), ('oracle_k3', '#D46241'), ('no_parent', '#49AA7B'), ('k1 (Binomial)', '#D69C31')]
    for li, (ln, lc) in enumerate(m_leg3):
        ctx.set_source_rgb(*hex_to_rgb(lc))
        ctx.rectangle(q3_x + li * 95, q3_y + 26, 12, 8)
        ctx.fill()
        draw_text(ctx, ln, q3_x + 16 + li * 95, q3_y + 30, size=9.0, color_hex='#475569')
        
    p3_x = q3_x + 40
    p3_y = q3_y + 60
    p3_w = q3_w - 55
    p3_h = 180
    
    draw_text(ctx, "Personalization Accuracy (%) across Skew Regimes", p3_x, p3_y - 8, size=10.0, bold=True, color_hex='#334151')
    for t in [40, 50, 60, 70, 80]:
        ty = p3_y + p3_h - ((t - 40.0) / 40.0) * p3_h
        ctx.set_source_rgb(0.92, 0.93, 0.94)
        ctx.set_line_width(0.7)
        ctx.move_to(p3_x, ty)
        ctx.line_to(p3_x + p3_w, ty)
        ctx.stroke()
        draw_text(ctx, str(t), p3_x - 6, ty, size=8.5, color_hex='#64748B', align='right')
        
    ctx.set_source_rgb(0.8, 0.82, 0.85)
    ctx.set_line_width(1.0)
    ctx.move_to(p3_x, p3_y + p3_h)
    ctx.line_to(p3_x + p3_w, p3_y + p3_h)
    ctx.stroke()
    
    q3_cats = ["Moderate Skew (a=0.5)", "Severe Skew (a=0.1)", "Extreme Skew (a=0.05)"]
    q3_acc = [
        [50.8, 53.2, 53.5, 53.6, 54.1],
        [65.9, 66.9, 66.6, 67.6, 67.4],
        [71.3, 71.5, 71.3, 71.4, 71.6]
    ]
    q3_b10 = [
        [44.1, 45.8, 47.5, 47.2, 48.5],
        [52.7, 53.5, 53.8, 53.3, 53.6],
        [58.5, 57.0, 56.7, 55.5, 55.2]
    ]
    
    stride3 = p3_w / len(q3_cats)
    bw3 = 22
    bg3 = 2.0
    gw3 = 5 * bw3 + 4 * bg3
    
    for c_idx, vals in enumerate(q3_acc):
        gc = p3_x + c_idx * stride3 + stride3 / 2
        gl = gc - gw3 / 2
        for m_idx, v in enumerate(vals):
            bx = gl + m_idx * (bw3 + bg3)
            bh = ((v - 40.0) / 40.0) * p3_h
            by = p3_y + p3_h - bh
            ctx.set_source_rgb(*hex_to_rgb(COLORS_5[m_idx]))
            ctx.rectangle(bx, by, bw3, bh)
            ctx.fill()
            draw_text(ctx, f"{v:.1f}", bx + bw3/2, by - 4, size=8.0, color_hex='#475569', align='center')
            
    p4_y = p3_y + p3_h + 40
    p4_h = 180
    draw_text(ctx, "Bottom-10% Tail Fairness (%) across Skew Regimes", p3_x, p4_y - 8, size=10.0, bold=True, color_hex='#334151')
    for t in [30, 40, 50, 60, 70]:
        ty = p4_y + p4_h - ((t - 30.0) / 40.0) * p4_h
        ctx.set_source_rgb(0.92, 0.93, 0.94)
        ctx.set_line_width(0.7)
        ctx.move_to(p3_x, ty)
        ctx.line_to(p3_x + p3_w, ty)
        ctx.stroke()
        draw_text(ctx, str(t), p3_x - 6, ty, size=8.5, color_hex='#64748B', align='right')
        
    ctx.set_source_rgb(0.8, 0.82, 0.85)
    ctx.set_line_width(1.0)
    ctx.move_to(p3_x, p4_y + p4_h)
    ctx.line_to(p3_x + p3_w, p4_y + p4_h)
    ctx.stroke()
    
    for c_idx, vals in enumerate(q3_b10):
        gc = p3_x + c_idx * stride3 + stride3 / 2
        gl = gc - gw3 / 2
        for m_idx, v in enumerate(vals):
            bx = gl + m_idx * (bw3 + bg3)
            bh = ((v - 30.0) / 40.0) * p4_h
            by = p4_y + p4_h - bh
            ctx.set_source_rgb(*hex_to_rgb(COLORS_5[m_idx]))
            ctx.rectangle(bx, by, bw3, bh)
            ctx.fill()
            draw_text(ctx, f"{v:.1f}", bx + bw3/2, by - 4, size=8.0, color_hex='#475569', align='center')
        draw_text(ctx, q3_cats[c_idx], gc, p4_y + p4_h + 16, size=9.5, bold=True, color_hex='#334151', align='center')

    # ==========================
    # Q4: Hardware Latency & Memory Scaling
    # ==========================
    q4_x, q4_y, q4_w = MW / 2 + 40, 680, 710
    draw_text(ctx, "4. Edge Memory Scaling & Step Latency Breakdown", q4_x, q4_y + 12, size=12.5, bold=True, color_hex='#1E293B')
    
    m_leg4 = [('FedAvg', '#4C4C4C'), ('Ditto', '#D46241'), ('FedHEP (Ours)', '#D69C31')]
    for li, (ln, lc) in enumerate(m_leg4):
        ctx.set_source_rgb(*hex_to_rgb(lc))
        ctx.rectangle(q4_x + li * 95, q4_y + 26, 12, 8)
        ctx.fill()
        draw_text(ctx, ln, q4_x + 16 + li * 95, q4_y + 30, size=9.0, color_hex='#475569')
        
    p4_x1 = q4_x + 40
    p4_w1 = q4_w - 55
    
    draw_text(ctx, "Batch Latency Breakdown (Forward + Backward + Optimizer)", p4_x1, p3_y - 8, size=10.0, bold=True, color_hex='#334151')
    for t in [0, 5, 10, 15, 20]:
        ty = p3_y + p3_h - (t / 20.0) * p3_h
        ctx.set_source_rgb(0.92, 0.93, 0.94)
        ctx.set_line_width(0.7)
        ctx.move_to(p4_x1, ty)
        ctx.line_to(p4_x1 + p4_w1, ty)
        ctx.stroke()
        draw_text(ctx, f"{t}ms", p4_x1 - 6, ty, size=8.5, color_hex='#64748B', align='right')
        
    ctx.set_source_rgb(0.8, 0.82, 0.85)
    ctx.set_line_width(1.0)
    ctx.move_to(p4_x1, p3_y + p3_h)
    ctx.line_to(p4_x1 + p4_w1, p3_y + p3_h)
    ctx.stroke()
    
    q4_lat_cats = ["Forward Pass", "Backward Pass", "Total Step"]
    q4_lat_data = [
        [2.22, 4.98, 2.03],
        [6.50, 10.94, 3.98],
        [9.25, 16.81, 6.45],
    ]
    stride4 = p4_w1 / len(q4_lat_cats)
    bw4 = 28
    bg4 = 3.0
    gw4 = 3 * bw4 + 2 * bg4
    
    for c_idx, vals in enumerate(q4_lat_data):
        gc = p4_x1 + c_idx * stride4 + stride4 / 2
        gl = gc - gw4 / 2
        for m_idx, v in enumerate(vals):
            bx = gl + m_idx * (bw4 + bg4)
            bh = (v / 20.0) * p3_h
            by = p3_y + p3_h - bh
            ctx.set_source_rgb(*hex_to_rgb(hw_colors[m_idx]))
            ctx.rectangle(bx, by, bw4, bh)
            ctx.fill()
            draw_text(ctx, f"{v:.2f}", bx + bw4/2, by - 4, size=8.0, color_hex='#475569', align='center')
        draw_text(ctx, q4_lat_cats[c_idx], gc, p3_y + p3_h + 16, size=9.5, bold=True, color_hex='#334151', align='center')
        
    draw_text(ctx, "Peak VRAM Scaling across Batch Sizes (MB)", p4_x1, p4_y - 8, size=10.0, bold=True, color_hex='#334151')
    for t in [0, 200, 400, 600, 800]:
        ty = p4_y + p4_h - (t / 900.0) * p4_h
        ctx.set_source_rgb(0.92, 0.93, 0.94)
        ctx.set_line_width(0.7)
        ctx.move_to(p4_x1, ty)
        ctx.line_to(p4_x1 + p4_w1, ty)
        ctx.stroke()
        draw_text(ctx, str(t), p4_x1 - 6, ty, size=8.5, color_hex='#64748B', align='right')
        
    ctx.set_source_rgb(0.8, 0.82, 0.85)
    ctx.set_line_width(1.0)
    ctx.move_to(p4_x1, p4_y + p4_h)
    ctx.line_to(p4_x1 + p4_w1, p4_y + p4_h)
    ctx.stroke()
    
    q4_b_cats = ["B = 16", "B = 32", "B = 64", "B = 128"]
    q4_mem_data = [
        [60.6, 121.2, 63.0],
        [108.6, 217.2, 113.4],
        [204.6, 409.2, 214.2],
        [396.6, 793.2, 415.8],
    ]
    stride_b = p4_w1 / len(q4_b_cats)
    bw_b = 24
    bg_b = 2.5
    gw_b = 3 * bw_b + 2 * bg_b
    
    for c_idx, vals in enumerate(q4_mem_data):
        gc = p4_x1 + c_idx * stride_b + stride_b / 2
        gl = gc - gw_b / 2
        for m_idx, v in enumerate(vals):
            bx = gl + m_idx * (bw_b + bg_b)
            bh = (v / 900.0) * p4_h
            by = p4_y + p4_h - bh
            ctx.set_source_rgb(*hex_to_rgb(hw_colors[m_idx]))
            ctx.rectangle(bx, by, bw_b, bh)
            ctx.fill()
            draw_text(ctx, f"{int(v)}", bx + bw_b/2, by - 4, size=8.0, color_hex='#475569', align='center')
        draw_text(ctx, q4_b_cats[c_idx], gc, p4_y + p4_h + 16, size=9.5, bold=True, color_hex='#334151', align='center')

    master_png = os.path.join(plots_dir, "master_experimental_dashboard.png")
    master_svg = os.path.join(plots_dir, "master_experimental_dashboard.svg")
    surface.write_to_png(master_png)
    shutil.copy(master_png, os.path.join(art_dir, "master_experimental_dashboard.png"))
    
    svg_surf = cairo.SVGSurface(master_svg, MW, MH)
    svg_ctx = cairo.Context(svg_surf)
    svg_surf.finish()
    shutil.copy(master_svg, os.path.join(art_dir, "master_experimental_dashboard.svg"))
    print("Master Dashboard rendered successfully!")

def generate_all():
    plots_dir = "/home/khanh/Topology-aware-FDL/outputs/plots"
    art_dir = "/home/khanh/.gemini/antigravity/brain/9a3a09db-6c2f-49f3-921f-13631116a858"
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(art_dir, exist_ok=True)
    
    # 1. Hardware chart
    png_path = os.path.join(plots_dir, "hardware_efficiency_reference_style.png")
    svg_path = os.path.join(plots_dir, "hardware_efficiency_reference_style.svg")
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, W * 2, H * 2)
    ctx = cairo.Context(surface)
    ctx.scale(2.0, 2.0)
    draw_hardware_chart(ctx)
    surface.write_to_png(png_path)
    shutil.copy(png_path, os.path.join(art_dir, "hardware_efficiency_reference_style.png"))
    
    svg_surf = cairo.SVGSurface(svg_path, W, H)
    svg_ctx = cairo.Context(svg_surf)
    draw_hardware_chart(svg_ctx)
    svg_surf.finish()
    shutil.copy(svg_path, os.path.join(art_dir, "hardware_efficiency_reference_style.svg"))
    print("Hardware chart generated successfully.")
    
    # 2. Master Dashboard
    draw_master_dashboard()

if __name__ == "__main__":
    generate_all()
