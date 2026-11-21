#!/usr/bin/env python3
"""
Exact reproduction of the user's reference chart style:
- Clean 1024x651 canvas.
- Top-left bold title with top-right 2-row x 3-column legend.
- Two stacked horizontal subplots (Accuracy and Fairness).
- Minimal open grid (no card/box frames), subtle horizontal gridlines.
- Direct value labels above each bar.
- Exact palette from reference: #4C4C4C, #3E72D1, #D46241, #49AA7B, #D69C31.
"""

import os
import shutil
import cairo

W = 1024
H = 651

# Exact colors from reference image
COLORS = {
    'FedAvg': '#4C4C4C',             # dark gray
    'FedRep': '#3E72D1',             # vibrant blue
    'Ditto': '#D46241',              # coral / terracotta
    'FedHEP (Legacy v1)': '#49AA7B', # sea green
    'FedHEP (Current v2)': '#D69C31',# mustard / gold
}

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
    ctx.rotate(-1.5707963) # -90 degrees
    ctx.move_to(-extents.width / 2.0 - extents.x_bearing, -extents.height / 2.0 - extents.y_bearing)
    ctx.set_source_rgb(*hex_to_rgb(color_hex))
    ctx.show_text(text)
    ctx.restore()

def draw_figure(ctx):
    # Pure white background
    ctx.set_source_rgb(1.0, 1.0, 1.0)
    ctx.paint()
    
    # 1. Top Title (left) - Clean, concise, no overlap with legend
    draw_text(ctx, "50-Client Scalability · FedHEP (Ours) vs Legacy & Baselines", 
              x=16, y=36, size=13.0, bold=True, color_hex='#111827')
    
    # 2. Legend (top right, 2 rows x 3 columns)
    legend_items = [
        # Col 1
        ('FedAvg', COLORS['FedAvg'], 570, 24),
        ('FedRep', COLORS['FedRep'], 570, 42),
        # Col 2
        ('Ditto', COLORS['Ditto'], 695, 24),
        ('FedHEP (Legacy v1)', COLORS['FedHEP (Legacy v1)'], 695, 42),
        # Col 3
        ('FedHEP (Current v2)', COLORS['FedHEP (Current v2)'], 845, 24),
    ]
    
    for label, col, lx, ly in legend_items:
        ctx.set_source_rgb(*hex_to_rgb(col))
        ctx.rectangle(lx, ly - 5, 15, 9)
        ctx.fill()
        draw_text(ctx, label, lx + 22, ly, size=10, color_hex='#374151')
        
    # Categories
    categories = [
        "Severe (alpha=0.1)\nClosed-set",
        "Severe (alpha=0.1)\nOpen-set",
        "Moderate (alpha=0.5)\nClosed-set",
        "Moderate (alpha=0.5)\nOpen-set",
    ]
    
    methods = ['FedAvg', 'FedRep', 'Ditto', 'FedHEP (Legacy v1)', 'FedHEP (Current v2)']
    
    # Row 1: Mean Accuracy
    acc_data = [
        [30.2, 40.7, 36.9, 35.4, 48.1], # Severe Closed
        [15.8, 40.7, 36.9, 27.5, 43.5], # Severe Open
        [35.3, 23.8, 29.2, 37.2, 38.6], # Moderate Closed
        [30.9, 23.8, 29.2, 33.8, 36.5], # Moderate Open
    ]
    
    # Row 2: Bottom-10% Fairness
    b10_data = [
        [11.8, 16.2, 13.1, 10.8, 23.7], # Severe Closed
        [4.6, 16.2, 13.1, 4.8, 15.2],  # Severe Open
        [21.6, 8.7, 10.2, 21.5, 23.9], # Moderate Closed
        [16.3, 8.7, 10.2, 20.3, 21.9], # Moderate Open
    ]
    
    plot_x = 65
    plot_w = 930
    
    # ==========================================
    # SUBPLOT 1: Accuracy (Top)
    # ==========================================
    sub1_y = 100
    sub1_h = 175
    draw_text(ctx, "Accuracy", x=60, y=sub1_y - 12, size=13, bold=True, color_hex='#111827')
    draw_rotated_text(ctx, "Accuracy of clients (%)", x=22, y=sub1_y + sub1_h / 2, size=11, color_hex='#374151')
    
    # Y-axis ticks: 0, 10, 20, 30, 40, 50, 60
    y_max_1 = 60.0
    for tick in [0, 10, 20, 30, 40, 50, 60]:
        ty = sub1_y + sub1_h - (tick / y_max_1) * sub1_h
        ctx.set_source_rgb(0.92, 0.93, 0.94)
        ctx.set_line_width(0.8)
        ctx.move_to(plot_x, ty)
        ctx.line_to(plot_x + plot_w, ty)
        ctx.stroke()
        draw_text(ctx, str(tick), plot_x - 8, ty, size=10, color_hex='#6B7280', align='right')
        
    # Baseline line at tick 0
    ctx.set_source_rgb(0.8, 0.82, 0.85)
    ctx.set_line_width(1.0)
    ctx.move_to(plot_x, sub1_y + sub1_h)
    ctx.line_to(plot_x + plot_w, sub1_y + sub1_h)
    ctx.stroke()
    
    n_cats = len(categories)
    cat_stride = plot_w / n_cats
    bar_w = 26
    bar_gap = 1.5
    total_group_w = 5 * bar_w + 4 * bar_gap
    
    for c_idx, vals in enumerate(acc_data):
        group_center = plot_x + c_idx * cat_stride + cat_stride / 2
        group_left = group_center - total_group_w / 2
        
        for m_idx, val in enumerate(vals):
            m_name = methods[m_idx]
            bx = group_left + m_idx * (bar_w + bar_gap)
            bh = (val / y_max_1) * sub1_h
            by = sub1_y + sub1_h - bh
            
            ctx.set_source_rgb(*hex_to_rgb(COLORS[m_name]))
            ctx.rectangle(bx, by, bar_w, bh)
            ctx.fill()
            
            draw_text(ctx, f"{val:.1f}", bx + bar_w / 2, by - 6, size=9.5, color_hex='#4B5563', align='center')
            
        ctx.set_source_rgb(0.75, 0.78, 0.82)
        ctx.set_line_width(1.0)
        ctx.move_to(group_center, sub1_y + sub1_h)
        ctx.line_to(group_center, sub1_y + sub1_h + 4)
        ctx.stroke()

    # ==========================================
    # SUBPLOT 2: Fairness (Bottom)
    # ==========================================
    sub2_y = 350
    sub2_h = 175
    draw_text(ctx, "Fairness (Bottom-10% worst-decile client accuracy)", x=60, y=sub2_y - 12, size=13, bold=True, color_hex='#111827')
    draw_rotated_text(ctx, "Bottom-10% client accuracy (%)", x=22, y=sub2_y + sub2_h / 2, size=11, color_hex='#374151')
    
    # Y-axis ticks: 0, 5, 10, 15, 20, 25, 30
    y_max_2 = 30.0
    for tick in [0, 5, 10, 15, 20, 25, 30]:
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
            m_name = methods[m_idx]
            bx = group_left + m_idx * (bar_w + bar_gap)
            bh = (val / y_max_2) * sub2_h
            by = sub2_y + sub2_h - bh
            
            ctx.set_source_rgb(*hex_to_rgb(COLORS[m_name]))
            ctx.rectangle(bx, by, bar_w, bh)
            ctx.fill()
            
            draw_text(ctx, f"{val:.1f}", bx + bar_w / 2, by - 6, size=9.5, color_hex='#4B5563', align='center')
            
        ctx.set_source_rgb(0.75, 0.78, 0.82)
        ctx.set_line_width(1.0)
        ctx.move_to(group_center, sub2_y + sub2_h)
        ctx.line_to(group_center, sub2_y + sub2_h + 4)
        ctx.stroke()
        
        cat_lines = categories[c_idx].split('\n')
        draw_text(ctx, cat_lines[0], group_center, sub2_y + sub2_h + 18, size=11, bold=True, color_hex='#374151', align='center')
        draw_text(ctx, cat_lines[1], group_center, sub2_y + sub2_h + 32, size=10, color_hex='#6B7280', align='center')

def render_all():
    out_png = "/home/khanh/Topology-aware-FDL/outputs/plots/scalability_50clients_reference_style.png"
    art_png = "/home/khanh/.gemini/antigravity/brain/9a3a09db-6c2f-49f3-921f-13631116a858/scalability_50clients_reference_style.png"
    out_svg = "/home/khanh/Topology-aware-FDL/outputs/plots/scalability_50clients_reference_style.svg"
    art_svg = "/home/khanh/.gemini/antigravity/brain/9a3a09db-6c2f-49f3-921f-13631116a858/scalability_50clients_reference_style.svg"
    
    # High-resolution PNG (2x supersampling)
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, W * 2, H * 2)
    ctx = cairo.Context(surface)
    ctx.scale(2.0, 2.0)
    draw_figure(ctx)
    surface.write_to_png(out_png)
    shutil.copy(out_png, art_png)
    
    # Vector SVG
    svg_surf = cairo.SVGSurface(out_svg, W, H)
    svg_ctx = cairo.Context(svg_surf)
    draw_figure(svg_ctx)
    svg_surf.finish()
    shutil.copy(out_svg, art_svg)
    
    print("Rendered reference-style chart successfully.")

if __name__ == "__main__":
    render_all()
