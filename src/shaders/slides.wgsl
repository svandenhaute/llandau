// Slides: flat colored triangles (tessellated paths) and textured quads
// (images), drawn in frame units and blended as written (sRGB values, as
// cairo does); then downsampled from the supersampled target.

struct Frame {
    // frame units to clip space (the zoom included)
    scale: vec2<f32>,
    // the frame point at the middle of the viewport (the zoom's center)
    offset: vec2<f32>,
    // 1 when the final target decodes sRGB (blit only)
    srgb: f32,
    _pad0: f32,
    _pad1: vec2<f32>,
};
@group(0) @binding(0) var<uniform> frame: Frame;

struct ShapeOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn shape_vs(@location(0) position: vec2<f32>, @location(1) color: vec4<f32>) -> ShapeOut {
    var out: ShapeOut;
    out.clip = vec4((position - frame.offset) * frame.scale, 0.0, 1.0);
    out.color = color;
    return out;
}

@fragment
fn shape_fs(in: ShapeOut) -> @location(0) vec4<f32> {
    return in.color;
}

// A profiler trace: one instanced quad per box, its time window (µs) mapped onto its
// rectangle, so that zooming and panning it only changes this uniform.
struct TraceView {
    // left, top, width, height (frame units)
    rect: vec4<f32>,
    // the times at the rectangle's left and right edges
    window: vec2<f32>,
    rows: f32,
    // the narrowest box drawn (a pixel, in frame units)
    min_width: f32,
};
@group(1) @binding(2) var<uniform> trace: TraceView;

@vertex
fn trace_vs(
    @builtin(vertex_index) index: u32,
    @location(0) start: f32,
    @location(1) duration: f32,
    @location(2) row: f32,
    @location(3) color: vec4<f32>,
) -> ShapeOut {
    let scale = trace.rect.z / (trace.window.y - trace.window.x);
    let left = (start - trace.window.x) * scale;
    let right = max((start + duration - trace.window.x) * scale, left + trace.min_width);
    let height = trace.rect.w / trace.rows;
    let top = trace.rect.y - row * height;
    // two triangles; clipped to the rectangle (a box out of it collapses onto its edge)
    let corner = array(vec2(0.0, 0.0), vec2(0.0, 1.0), vec2(1.0, 0.0), vec2(1.0, 0.0), vec2(0.0, 1.0), vec2(1.0, 1.0))[index];
    let x = clamp(mix(left, right, corner.x), 0.0, trace.rect.z);
    let y = top - corner.y * 0.85 * height;
    var out: ShapeOut;
    out.clip = vec4((vec2(trace.rect.x + x, y) - frame.offset) * frame.scale, 0.0, 1.0);
    out.color = color;
    return out;
}

@group(1) @binding(0) var image: texture_2d<f32>;
@group(1) @binding(1) var image_sampler: sampler;

struct ImageOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) opacity: f32,
};

@vertex
fn image_vs(@location(0) position: vec2<f32>, @location(1) uv: vec2<f32>, @location(2) opacity: f32) -> ImageOut {
    var out: ImageOut;
    out.clip = vec4((position - frame.offset) * frame.scale, 0.0, 1.0);
    out.uv = uv;
    out.opacity = opacity;
    return out;
}

@fragment
fn image_fs(in: ImageOut) -> @location(0) vec4<f32> {
    let c = textureSample(image, image_sampler, in.uv);
    if in.opacity < 0.0 {
        // a round live view: only the ellipse inscribed in its rectangle, its edge antialiased
        let r = length((in.uv - vec2(0.5)) * 2.0);
        let w = max(fwidth(r), 1e-4);
        return vec4(c.rgb, c.a * -in.opacity * (1.0 - smoothstep(1.0 - w, 1.0, r)));
    }
    return vec4(c.rgb, c.a * in.opacity);
}

@fragment
fn layer_fs(in: ImageOut) -> @location(0) vec4<f32> {
    // a fade's layer, drawn over transparent black: its colors are premultiplied
    let c = textureSample(image, image_sampler, in.uv);
    let rgb = select(c.rgb / c.a, vec3(0.0), c.a <= 0.0);
    return vec4(rgb, c.a * in.opacity);
}

struct BlitOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn blit_vs(@builtin(vertex_index) index: u32) -> BlitOut {
    // one triangle covering the viewport
    let uv = vec2(f32((index << 1u) & 2u), f32(index & 2u));
    var out: BlitOut;
    out.clip = vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.uv = uv;
    return out;
}

fn decode(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3(2.4)), c / 12.92, c <= vec3(0.04045));
}

@fragment
fn blit_fs(in: BlitOut) -> @location(0) vec4<f32> {
    // halfway between the texels of each 2x2 block: the linear filter averages them
    let c = textureSample(image, image_sampler, in.uv);
    if frame.srgb > 0.5 {
        return vec4(decode(c.rgb), c.a);
    }
    return c;
}
