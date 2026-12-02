//! Text over profiler traces: each box's name, cut to the box's width (with an
//! ellipsis), its processes' names in a gutter on the left (turned to read upwards),
//! and in the player a tooltip with the full name and duration of the
//! box under the cursor, and for a clicked launch (or GPU box) an arrow from the
//! launch to what it launched. Laid out and drawn with egui (the live views' overlays
//! use it too) over the finished slide, at the target's resolution, so it is
//! re-cut as the trace zooms and shows in exports.

use std::collections::HashMap;
use std::sync::Arc;

use egui::{Align2, Color32, FontId, Pos2, Rect, Stroke, StrokeKind, pos2, vec2};

use super::timeline::{Timeline, TraceBox, TraceSpan};
use super::zoom::Zoom;

/// A box's height that its label fills at most (the rest is margin).
const FILL: f32 = 0.7;
/// The smallest label drawn, in pixels.
const MIN_PIXELS: f32 = 5.0;

/// One egui context and renderer per target format: a renderer gets egui's font atlas
/// only once, from its own context.
#[derive(Default)]
pub struct Labels {
    targets: HashMap<wgpu::TextureFormat, (egui::Context, egui_wgpu::Renderer)>,
    /// the deck's font file, used before egui's own
    font: Option<Arc<Vec<u8>>>,
}

impl Labels {
    pub fn set_font(&mut self, data: Vec<u8>) {
        self.font = Some(Arc::new(data));
        self.targets.clear();
    }

    /// Draw the labels of the traces shown at `time` over `target` (`size` pixels, the slide
    /// letterboxed in it, magnified by `zoom`; each trace showing `windows[trace]`), and the
    /// tooltip of the box under `hover` (pixels).
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        timeline: &Timeline,
        windows: &[[f32; 2]],
        time: f64,
        target: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        size: (u32, u32),
        zoom: &Zoom,
        hover: Option<(f64, f64)>,
        selected: Option<(usize, usize)>,
    ) {
        if timeline.traces_at(time).next().is_none() {
            return;
        }
        let font = self.font.clone();
        let (ctx, renderer) = self.targets.entry(format).or_insert_with(|| {
            let ctx = egui::Context::default();
            if let Some(data) = font {
                let family = egui::epaint::text::InsertFontFamily {
                    family: egui::FontFamily::Proportional,
                    priority: egui::epaint::text::FontPriority::Highest,
                };
                let data = egui::FontData::from_owned(data.as_ref().clone());
                ctx.add_font(egui::epaint::text::FontInsert::new("deck", data, vec![family]));
            }
            let options = egui_wgpu::RendererOptions { msaa_samples: 1, depth_stencil_format: None, dithering: false, ..Default::default() };
            (ctx, egui_wgpu::Renderer::new(device, format, options))
        });
        // one point per pixel
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(size.0 as f32, size.1 as f32));
        let input = egui::RawInput { screen_rect: Some(screen), ..Default::default() };
        let output = ctx.run_ui(input, |ui| {
            let painter = ui.ctx().layer_painter(egui::LayerId::background());
            let mut tooltip = None;
            for span in timeline.traces_at(time).map(|i| timeline.trace_spans[i]) {
                let trace = &timeline.traces[span.trace];
                let Some(place) = Place::new(timeline, span, windows, zoom, size) else { continue };
                let Place { left, top, row, per_unit, region, window: [t0, t1], .. } = place;
                let pixel = |x, y| place.pixel(x, y);
                let text = (span.text_size.min(FILL * 0.85 * row) * per_unit).max(0.0);
                // each process's label, centered on its lanes, in the gutter's middle
                let [r, g, b, a] = span.text_color.map(|c| (c * 255.0).round() as u8);
                let ink = Color32::from_rgba_unmultiplied(r, g, b, a);
                for (name, first, end) in &trace.groups {
                    let (high, low) = (pixel(left - span.gutter / 2.0, top - first * row), pixel(left, top - (end - 0.15) * row));
                    // smaller (down to 60%) rather than cut, for a group of few lanes
                    let (size, room) = (span.text_size * per_unit, low.y - high.y);
                    let width = painter.layout_no_wrap(name.clone(), FontId::proportional(size), ink).size().x;
                    let font = FontId::proportional(size * (0.95 * room / width).clamp(0.6, 1.0));
                    if let Some(galley) = fit(&painter, name, font, ink, room) {
                        let center = pos2(high.x, (high.y + low.y) / 2.0);
                        let shape = egui::epaint::TextShape::new(center - galley.size() / 2.0, galley, ink);
                        painter.add(shape.with_angle_and_anchor(-std::f32::consts::FRAC_PI_2, Align2::CENTER_CENTER));
                    }
                }
                for (b, name) in trace.boxes.iter().zip(&trace.names) {
                    if name.is_empty() || b.start > t1 || b.start + b.duration < t0 {
                        continue;
                    }
                    let rect = place.rect(b).intersect(region);
                    if let Some((x, y)) = hover
                        && rect.contains(pos2(x as f32, y as f32))
                    {
                        tooltip = Some((name.as_str(), b.duration, text));
                    }
                    if text >= MIN_PIXELS && rect.width() > text {
                        let color = if luminance(b.color) > 0.5 { Color32::from_gray(20) } else { Color32::WHITE };
                        label(&painter.with_clip_rect(rect.intersect(region)), rect, name, FontId::proportional(text), color);
                    }
                }
            }
            if let Some((trace, index)) = selected
                && let Some(span) = timeline.traces_at(time).map(|i| timeline.trace_spans[i]).find(|s| s.trace == trace)
                && let Some(place) = Place::new(timeline, span, windows, zoom, size)
            {
                show_launch(&painter.with_clip_rect(place.region), &place, &timeline.traces[trace], index, span.text_color);
            }
            if let (Some((name, duration, text)), Some((x, y))) = (tooltip, hover) {
                show_tooltip(&painter, pos2(x as f32, y as f32), name, duration, text.max(14.0));
            }
        });
        paint(renderer, device, queue, ctx, output, target, size);
    }
}

/// The box (trace, box index) shown at `at` (pixels) with a launch link (a correlation): one
/// that can be clicked.
#[allow(clippy::too_many_arguments)]
pub fn linked_box_at(
    timeline: &Timeline,
    windows: &[[f32; 2]],
    time: f64,
    zoom: &Zoom,
    size: (u32, u32),
    at: (f64, f64),
) -> Option<(usize, usize)> {
    let at = pos2(at.0 as f32, at.1 as f32);
    timeline.traces_at(time).rev().map(|i| timeline.trace_spans[i]).find_map(|span| {
        let place = Place::new(timeline, span, windows, zoom, size)?;
        let trace = &timeline.traces[span.trace];
        (0..trace.boxes.len())
            .find(|&i| trace.correlations.get(i).is_some_and(|&c| c >= 0) && place.rect(&trace.boxes[i]).intersect(place.region).contains(at))
            .map(|i| (span.trace, i))
    })
}

/// Where a shown trace's boxes are: its rectangle (frame units), its time window, its rows,
/// and its region in pixels of a target of `size`.
struct Place<'a> {
    timeline: &'a Timeline,
    zoom: &'a Zoom,
    size: (u32, u32),
    left: f32,
    top: f32,
    width: f32,
    row: f32,
    window: [f32; 2],
    per_unit: f32,
    region: Rect,
}

impl<'a> Place<'a> {
    fn new(timeline: &'a Timeline, span: TraceSpan, windows: &[[f32; 2]], zoom: &'a Zoom, size: (u32, u32)) -> Option<Self> {
        let window = *windows.get(span.trace)?;
        let [cx, cy, w, h] = span.rect;
        let row = h / timeline.traces[span.trace].rows.max(1.0);
        let mut place = Place { timeline, zoom, size, left: cx - w / 2.0, top: cy + h / 2.0, width: w, row, window, per_unit: 0.0, region: Rect::NOTHING };
        place.region = Rect::from_two_pos(place.pixel(place.left, place.top), place.pixel(place.left + w, place.top - h));
        place.per_unit = place.region.width() / w; // pixels per frame unit
        Some(place)
    }

    fn pixel(&self, x: f32, y: f32) -> Pos2 {
        let [px, py] = self.zoom.pixel_of(self.timeline.frame, self.size, [x, y]);
        pos2(px, py)
    }

    /// A box's rectangle in pixels as the shader places it (at least a pixel wide), not cut
    /// to the region.
    fn rect(&self, b: &TraceBox) -> Rect {
        let [t0, t1] = self.window;
        let scale = self.width / (t1 - t0);
        let x0 = (b.start - t0) * scale;
        let x1 = ((b.start + b.duration - t0) * scale).max(x0 + 1.0 / self.per_unit);
        let y = self.top - b.row * self.row;
        Rect::from_two_pos(self.pixel(self.left + x0, y), self.pixel(self.left + x1, y - 0.85 * self.row))
    }
}

/// Box `index` and the boxes sharing its correlation, outlined, with an arrow from each launch
/// (bottom, at its start) to each box it launched (top, at its start).
fn show_launch(painter: &egui::Painter, place: &Place, trace: &super::timeline::Trace, index: usize, color: [f32; 4]) {
    let Some(&correlation) = trace.correlations.get(index).filter(|&&c| c >= 0) else { return };
    let [r, g, b, a] = color.map(|c| (c * 255.0).round() as u8);
    let ink = Color32::from_rgba_unmultiplied(r, g, b, a);
    let stroke = Stroke::new(2.0, ink);
    let ends: Vec<usize> = (0..trace.boxes.len()).filter(|&i| trace.correlations[i] == correlation).collect();
    for &i in &ends {
        painter.rect_stroke(place.rect(&trace.boxes[i]), 0.0, stroke, StrokeKind::Outside);
    }
    for &from in ends.iter().filter(|&&i| trace.launches[i]) {
        for &to in ends.iter().filter(|&&i| !trace.launches[i]) {
            let (a, b) = (place.rect(&trace.boxes[from]).left_bottom(), place.rect(&trace.boxes[to]).left_top());
            // leaving and arriving vertically, like Perfetto's flows
            let bend = vec2(0.0, 0.5 * (b.y - a.y));
            painter.add(egui::epaint::CubicBezierShape::from_points_stroke([a, a + bend, b - bend, b], false, Color32::TRANSPARENT, stroke));
            let head = 4.0 * stroke.width;
            let down = if b.y >= a.y { 1.0 } else { -1.0 };
            painter.add(egui::Shape::convex_polygon(
                vec![b, b + vec2(-0.6 * head, -down * head), b + vec2(0.6 * head, -down * head)],
                ink,
                Stroke::NONE,
            ));
        }
    }
}

/// Perceived brightness of an sRGB color, 0 to 1.
fn luminance(c: [f32; 4]) -> f32 {
    0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
}

/// `name` centered vertically at the left of `rect`, cut to fit with an ellipsis.
fn label(painter: &egui::Painter, rect: Rect, name: &str, font: FontId, color: Color32) {
    let margin = 0.25 * font.size;
    if let Some(galley) = fit(painter, name, font, color, rect.width() - 2.0 * margin) {
        let pos = pos2(rect.left() + margin, rect.center().y - galley.size().y / 2.0);
        painter.galley(pos, galley, color);
    }
}

/// `name` laid out no wider than `room`, cut with an ellipsis if need be; None when not even
/// one letter and the ellipsis fit.
fn fit(painter: &egui::Painter, name: &str, font: FontId, color: Color32, room: f32) -> Option<Arc<egui::Galley>> {
    let layout = |s: String| painter.layout_no_wrap(s, font.clone(), color);
    let mut galley = layout(name.to_string());
    if galley.size().x > room {
        let chars: Vec<char> = name.chars().collect();
        // a first guess from the full width, then shorter until it fits
        let mut n = ((chars.len() as f32 * room / galley.size().x) as usize).min(chars.len() - 1);
        loop {
            if n == 0 {
                return None;
            }
            galley = layout(chars[..n].iter().collect::<String>() + "…");
            if galley.size().x <= room {
                break;
            }
            n -= 1;
        }
    }
    Some(galley)
}

/// A box's full name and duration by the cursor, kept on the screen; black in either theme
/// (a control, not part of the slide, as the live views' panel).
fn show_tooltip(painter: &egui::Painter, at: Pos2, name: &str, duration: f32, text: f32) {
    let (fill, ink) = (Color32::from_gray(25), Color32::WHITE);
    let galley = painter.layout(format!("{name}\n{}", format_duration(duration as f64)), FontId::proportional(text), ink, 40.0 * text);
    let pad = 0.5 * text;
    let size = galley.size() + vec2(2.0 * pad, 2.0 * pad);
    let screen = painter.clip_rect();
    let mut min = at + vec2(text, text);
    min.x = min.x.min(screen.right() - size.x).max(0.0);
    if min.y + size.y > screen.bottom() {
        min.y = at.y - text - size.y;
    }
    let rect = Rect::from_min_size(min, size);
    painter.rect(rect, 0.3 * text, fill, Stroke::new(1.0, Color32::from_gray(128)), StrokeKind::Inside);
    painter.galley(min + vec2(pad, pad), galley, ink);
}

/// A duration in µs as Perfetto shows it: largest unit first, zero parts dropped
/// ("3ms 500us", "178us 400ns", "1s 2ms", "750ns").
pub fn format_duration(us: f64) -> String {
    let mut ns = (us * 1000.0).round().max(0.0) as u64;
    let mut parts = Vec::new();
    for (unit, size) in [("s", 1_000_000_000), ("ms", 1_000_000), ("us", 1_000), ("ns", 1)] {
        if ns >= size {
            parts.push(format!("{}{unit}", ns / size));
            ns %= size;
        }
    }
    if parts.is_empty() { "0ns".to_string() } else { parts.join(" ") }
}

/// Paint egui's output over `view` (kept: drawn over the slide).
fn paint(
    renderer: &mut egui_wgpu::Renderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    ctx: &egui::Context,
    output: egui::FullOutput,
    view: &wgpu::TextureView,
    size: (u32, u32),
) {
    let jobs = ctx.tessellate(output.shapes, output.pixels_per_point);
    let screen = egui_wgpu::ScreenDescriptor { size_in_pixels: [size.0, size.1], pixels_per_point: output.pixels_per_point };
    for (id, deltas) in &output.textures_delta.set {
        for delta in deltas {
            renderer.update_texture(device, queue, *id, delta);
        }
    }
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("labels") });
    renderer.update_buffers(device, queue, &mut encoder, &jobs, &screen);
    {
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("labels"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        renderer.render(&mut pass.forget_lifetime(), &jobs, &screen);
    }
    queue.submit([encoder.finish()]);
    for id in &output.textures_delta.free {
        renderer.free_texture(id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn durations_read_like_perfetto() {
        assert_eq!(format_duration(3500.0), "3ms 500us");
        assert_eq!(format_duration(178.4), "178us 400ns");
        assert_eq!(format_duration(1_002_000.0), "1s 2ms");
        assert_eq!(format_duration(0.75), "750ns");
        assert_eq!(format_duration(0.0), "0ns");
        assert_eq!(format_duration(1.632), "1us 632ns");
        assert_eq!(format_duration(1000.0), "1ms");
        assert_eq!(format_duration(2_000_000.001), "2s 1ns");
        assert_eq!(format_duration(16141.404), "16ms 141us 404ns");
        assert_eq!(format_duration(0.0004), "0ns"); // under half a nanosecond
    }
}
