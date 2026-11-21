#!/usr/bin/env python3
"""
Generate minimal reference-style charts for:
1. MobileNetV3 Edge Benchmarks (Accuracy & Tail Fairness)
2. CIFAR-100 ResNet-9 Topological Ablation Suite (Accuracy & Fairness)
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
# 1. MOBILENETV3 EDGE BENCHMARK
# ==============================================================================
def draw_mobilenet_chart(ctx):
    ctx.set_source_rgb(1.0, 1.0, 1.0)
    ctx.paint()
    
    # Title (clean, no overlap)
    draw_text(ctx, "MobileNetV3 Edge Deployment · FedHEP (Ours) vs Legacy & Baselines", 
              x=16, y=36, size=12.5, bold=True, color_hex='#111827')
    
    # Legend (placed on the right side)
    legend = [
        ('FedAvg (17.4ms, 152MB)', '#4C4C4C', 570, 24),
        ('Ditto (35.3ms, 296MB)', '#D46241', 775, 24),
        ('FedHEP Legacy v1 (18.2ms, 157MB)', '#49AA7B', 570, 42),
        ('FedHEP Current v2 (15.6ms, 157MB)', '#D69C31', 775, 42),
    ]
    for label, col, lx, ly in legend:
        ctx.set_source_rgb(*hex_to_rgb(col))
        ctx.rectangle(lx, ly - 5, 14, 9)
        ctx.fill()
        draw_text(ctx, label, lx + 20, ly, size=9.5, color_hex='#374151')
        
    categories = [
        "Extreme Skew (alpha=0.05)\nCIFAR-100, 15 clients",
        "Moderate Skew (alpha=0.5)\nCIFAR-100, 15 clients",
    ]
    colors = ['#4C4C4C', '#D46241', '#49AA7B', '#D69C31']
    
    acc_data = [
        [8.4, 31.9, 8.4, 22.6], # Extreme
        [11.0, 10.6, 2.0, 7.4], # Moderate
    ]
    
    b10_data = [
        [3.6, 19.7, 1.7, 13.6], # Extreme
        [6.3, 6.2, 0.4, 3.5],   # Moderate
    ]
    
    plot_x = 65
    plot_w = 930
    
    # --- Top Subplot: Accuracy ---
    sub1_y = 100
    sub1_h = 175
    draw_text(ctx, "Accuracy", x=60, y=sub1_y - 12, size=13, bold=True, color_hex='#111827')
    draw_rotated_text(ctx, "Mean accuracy of clients (%)", x=22, y=sub1_y + sub1_h / 2, size=11, color_hex='#374151')
    
    y_max_1 = 40.0
    for tick in [0, 10, 20, 30, 40]:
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
    
    n_cats = len(categories)
    cat_stride = plot_w / n_cats
    bar_w = 42
    bar_gap = 3.0
    total_group_w = 4 * bar_w + 3 * bar_gap
    
    for c_idx, vals in enumerate(acc_data):
        group_center = plot_x + c_idx * cat_stride + cat_stride / 2
        group_left = group_center - total_group_w / 2
        
        for m_idx, val in enumerate(vals):
            bx = group_left + m_idx * (bar_w + bar_gap)
            bh = (val / y_max_1) * sub1_h
            by = sub1_y + sub1_h - bh
            
            ctx.set_source_rgb(*hex_to_rgb(colors[m_idx]))
            ctx.rectangle(bx, by, bar_w, bh)
            ctx.fill()
            
            draw_text(ctx, f"{val:.1f}", bx + bar_w / 2, by - 6, size=9.5, color_hex='#4B5563', align='center')
            
        ctx.set_source_rgb(0.75, 0.78, 0.82)
        ctx.set_line_width(1.0)
        ctx.move_to(group_center, sub1_y + sub1_h)
        ctx.line_to(group_center, sub1_y + sub1_h + 4)
        ctx.stroke()

    # --- Bottom Subplot: Fairness ---
    sub2_y = 350
    sub2_h = 175
    draw_text(ctx, "Fairness (Bottom-10% worst-decile client accuracy)", x=60, y=sub2_y - 12, size=13, bold=True, color_hex='#111827')
    draw_rotated_text(ctx, "Bottom-10% client accuracy (%)", x=22, y=sub2_y + sub2_h / 2, size=11, color_hex='#374151')
    
    y_max_2 = 25.0
    for tick in [0, 5, 10, 15, 20, 25]:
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
    
    for c_idx, vals in enumerate(b10_data):
        group_center = plot_x + c_idx * cat_stride + cat_stride / 2
        group_left = group_center - total_group_w / 2
        
        for m_idx, val in enumerate(vals):
            bx = group_left + m_idx * (bar_w + bar_gap)
            bh = (val / y_max_2) * sub2_h
            by = sub2_y + sub2_h - bh
            
            ctx.set_source_rgb(*hex_to_rgb(colors[m_idx]))
            ctx.rectangle(bx, by, bar_w, bh)
            ctx.fill()
            
            draw_text(ctx, f"{val:.1f}", bx + bar_w / 2, by - 6, size=9.5, color_hex='#4B5563', align='center')
            
        ctx.set_source_rgb(0.75, 0.78, 0.82)
        ctx.set_line_width(1.0)
        ctx.move_to(group_center, sub2_y + sub2_h)
        ctx.line_to(group_center, sub2_y + sub2_h + 4)
        ctx.stroke()
        
        cat_lines = categories[c_idx].split('\n')
        draw_text(ctx, cat_lines[0], group_center, sub2_y + sub2_h + 18, size=11.5, bold=True, color_hex='#374151', align='center')
        draw_text(ctx, cat_lines[1], group_center, sub2_y + sub2_h + 32, size=10, color_hex='#6B7280', align='center')


# ==============================================================================
# 2. CIFAR-100 RESNET-9 ABLATION SUITE
# ==============================================================================
def draw_ablation_chart(ctx):
    ctx.set_source_rgb(1.0, 1.0, 1.0)
    ctx.paint()
    
    # Title (clean, no overlap)
    draw_text(ctx, "Topological Formulation Ablation · FedHEP Components", 
              x=16, y=36, size=13.0, bold=True, color_hex='#111827')
    
    # Legend
    legend = [
        ('topo_legacy', COLORS_5[0], 520, 24),
        ('topo_no_aclm', COLORS_5[1], 520, 42),
        ('topo_oracle_k3', COLORS_5[2], 660, 24),
        ('topo_no_parent', COLORS_5[3], 660, 42),
        ('topo_k1 (Binomial)', COLORS_5[4], 815, 24),
    ]
    for label, col, lx, ly in legend:
        ctx.set_source_rgb(*hex_to_rgb(col))
        ctx.rectangle(lx, ly - 5, 14, 9)
        ctx.fill()
        draw_text(ctx, label, lx + 20, ly, size=10, color_hex='#374151')
        
    categories = [
        "Moderate Skew (alpha=0.5)\nOverlapping client distributions",
        "Severe Skew (alpha=0.1)\nDominant local label skew",
        "Extreme Skew (alpha=0.05)\nSpecialized local label cohorts",
    ]
    
    acc_data = [
        [50.8, 53.2, 53.5, 53.6, 54.1], # Moderate
        [65.9, 66.9, 66.6, 67.6, 67.4], # Severe
        [71.3, 71.5, 71.3, 71.4, 71.6], # Extreme
    ]
    
    b10_data = [
        [44.1, 45.8, 47.5, 47.2, 48.5], # Moderate
        [52.7, 53.5, 53.8, 53.3, 53.6], # Severe
        [58.5, 57.0, 56.7, 55.5, 55.2], # Extreme
    ]
    
    plot_x = 65
    plot_w = 930
    
    # --- Top Subplot: Accuracy ---
    sub1_y = 100
    sub1_h = 175
    draw_text(ctx, "Accuracy", x=60, y=sub1_y - 12, size=13, bold=True, color_hex='#111827')
    draw_rotated_text(ctx, "Personalization accuracy (%)", x=22, y=sub1_y + sub1_h / 2, size=11, color_hex='#374151')
    
    y_min_1 = 40.0
    y_max_1 = 80.0
    for tick in [40, 50, 60, 70, 80]:
        ty = sub1_y + sub1_h - ((tick - y_min_1) / (y_max_1 - y_min_1)) * sub1_h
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
    
    n_cats = len(categories)
    cat_stride = plot_w / n_cats
    bar_w = 28
    bar_gap = 2.0
    total_group_w = 5 * bar_w + 4 * bar_gap
    
    for c_idx, vals in enumerate(acc_data):
        group_center = plot_x + c_idx * cat_stride + cat_stride / 2
        group_left = group_center - total_group_w / 2
        
        for m_idx, val in enumerate(vals):
            bx = group_left + m_idx * (bar_w + bar_gap)
            bh = ((val - y_min_1) / (y_max_1 - y_min_1)) * sub1_h
            by = sub1_y + sub1_h - bh
            
            ctx.set_source_rgb(*hex_to_rgb(COLORS_5[m_idx]))
            ctx.rectangle(bx, by, bar_w, bh)
            ctx.fill()
            
            draw_text(ctx, f"{val:.1f}", bx + bar_w / 2, by - 6, size=9.5, color_hex='#4B5563', align='center')
            
        ctx.set_source_rgb(0.75, 0.78, 0.82)
        ctx.set_line_width(1.0)
        ctx.move_to(group_center, sub1_y + sub1_h)
        ctx.line_to(group_center, sub1_y + sub1_h + 4)
        ctx.stroke()

    # --- Bottom Subplot: Fairness ---
    sub2_y = 350
    sub2_h = 175
    draw_text(ctx, "Fairness (Bottom-10% worst-decile client accuracy)", x=60, y=sub2_y - 12, size=13, bold=True, color_hex='#111827')
    draw_rotated_text(ctx, "Bottom-10% client accuracy (%)", x=22, y=sub2_y + sub2_h / 2, size=11, color_hex='#374151')
    
    y_min_2 = 30.0
    y_max_2 = 70.0
    for tick in [30, 40, 50, 60, 70]:
        ty = sub2_y + sub2_h - ((tick - y_min_2) / (y_max_2 - y_min_2)) * sub2_h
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
    
    for c_idx, vals in enumerate(b10_data):
        group_center = plot_x + c_idx * cat_stride + cat_stride / 2
        group_left = group_center - total_group_w / 2
        
        for m_idx, val in enumerate(vals):
            bx = group_left + m_idx * (bar_w + bar_gap)
            bh = ((val - y_min_2) / (y_max_2 - y_min_2)) * sub2_h
            by = sub2_y + sub2_h - bh
            
            ctx.set_source_rgb(*hex_to_rgb(COLORS_5[m_idx]))
            ctx.rectangle(bx, by, bar_w, bh)
            ctx.fill()
            
            draw_text(ctx, f"{val:.1f}", bx + bar_w / 2, by - 6, size=9.5, color_hex='#4B5563', align='center')
            
        ctx.set_source_rgb(0.75, 0.78, 0.82)
        ctx.set_line_width(1.0)
        ctx.move_to(group_center, sub2_y + sub2_h)
        ctx.line_to(group_center, sub2_y + sub2_h + 4)
        ctx.stroke()
        
        cat_lines = categories[c_idx].split('\n')
        draw_text(ctx, cat_lines[0], group_center, sub2_y + sub2_h + 18, size=11.5, bold=True, color_hex='#374151', align='center')
        draw_text(ctx, cat_lines[1], group_center, sub2_y + sub2_h + 32, size=10, color_hex='#6B7280', align='center')

def generate_all():
    plots_dir = "/home/khanh/Topology-aware-FDL/outputs/plots"
    art_dir = "/home/khanh/.gemini/antigravity/brain/9a3a09db-6c2f-49f3-921f-13631116a858"
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(art_dir, exist_ok=True)
    
    jobs = [
        ("mobilenet_edge_reference_style", draw_mobilenet_chart),
        ("ablation_cifar100_reference_style", draw_ablation_chart)
    ]
    
    for name, fn in jobs:
        png_path = os.path.join(plots_dir, f"{name}.png")
        svg_path = os.path.join(plots_dir, f"{name}.svg")
        
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, W * 2, H * 2)
        ctx = cairo.Context(surface)
        ctx.scale(2.0, 2.0)
        fn(ctx)
        surface.write_to_png(png_path)
        shutil.copy(png_path, os.path.join(art_dir, f"{name}.png"))
        
        svg_surf = cairo.SVGSurface(svg_path, W, H)
        svg_ctx = cairo.Context(svg_surf)
        fn(svg_ctx)
        svg_surf.finish()
        shutil.copy(svg_path, os.path.join(art_dir, f"{name}.svg"))
        
        print(f"Generated: {name}.png and {name}.svg")

if __name__ == "__main__":
    generate_all()
