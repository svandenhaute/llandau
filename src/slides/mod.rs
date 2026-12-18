//! Slides without videos: a deck is a timeline of shapes and images that is
//! drawn live, at any moment, in a window or offscreen (see `timeline`).
//! Python builds the timeline (llandau.scene); this draws and presents it.

pub mod labels;
pub mod live;
pub mod paint;
pub mod player;
pub mod svg;
pub mod zoom;
pub mod timeline;

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use crate::Viewer;
use crate::render::{Gpu, Offscreen};
use live::{Entry, Lives};
use crate::{runtime_error, value_error};
use paint::{Image, Painter};
use timeline::{Clip, Kind, LiveSpan, Mark, Placement, Rate, Shape, SplineSpan, Style, Timeline, Trace, TraceBox, TraceSpan};

/// A deck's timeline, drawn with its own GPU device.
#[pyclass(unsendable, module = "llandau._core")]
pub struct Slides {
    timeline: Timeline,
    images: Vec<Image>,
    lives: Lives,
    /// made when first drawn
    gpu: Option<(Gpu, Painter)>,
    offscreen: Option<Offscreen>,
}

impl Slides {
    fn gpu(&mut self) -> PyResult<&mut (Gpu, Painter)> {
        if self.gpu.is_none() {
            let gpu = Gpu::shared().map_err(runtime_error)?;
            let painter = Painter::new(&gpu.device);
            self.gpu = Some((gpu, painter));
        }
        Ok(self.gpu.as_mut().unwrap())
    }
}

#[pymethods]
impl Slides {
    /// frame: width and height of the frame (manim's 14.22 × 8 units);
    /// background: RGBA.
    #[new]
    #[pyo3(signature = (frame = (128.0 / 9.0, 8.0), background = (0.0, 0.0, 0.0, 1.0)))]
    fn new(frame: (f32, f32), background: (f32, f32, f32, f32)) -> Self {
        let (r, g, b, a) = background;
        Slides {
            timeline: Timeline { background: [r, g, b, a], frame: [frame.0, frame.1], ..Default::default() },
            images: Vec::new(),
            lives: Lives::default(),
            gpu: None,
            offscreen: None,
        }
    }

    #[getter]
    fn background(&self) -> (f32, f32, f32, f32) {
        let [r, g, b, a] = self.timeline.background;
        (r, g, b, a)
    }

    #[setter]
    fn set_background(&mut self, color: (f32, f32, f32, f32)) {
        self.timeline.background = [color.0, color.1, color.2, color.3];
    }

    /// A shape: cubic Bézier control points (4 per curve, (n, 2), frame
    /// units, y up) and its style: fill RGBA, stroke RGBA, stroke width, and
    /// optionally join (0 miter, 1 round, 2 bevel), cap (0 butt, 1 round,
    /// 2 square) and stacked (1: each subpath painted over the ones before).
    /// Returns its id.
    fn add_shape(&mut self, points: PyReadonlyArray2<f32>, style: PyReadonlyArray1<f32>) -> PyResult<usize> {
        let style = style.as_slice()?;
        if ![9, 11, 12].contains(&style.len()) {
            return Err(value_error("style: fill RGBA, stroke RGBA, stroke width (and join, cap, stacked)"));
        }
        let points = control_points(&points)?;
        self.timeline.shapes.push(Shape { points, style: Style::from_array(style) });
        Ok(self.timeline.shapes.len() - 1)
    }

    /// An RGBA image ((height, width, 4) uint8). Returns its id.
    fn add_image(&mut self, pixels: PyReadonlyArray3<u8>) -> PyResult<usize> {
        let shape = pixels.shape();
        if shape[2] != 4 {
            return Err(value_error("pixels: (height, width, 4) RGBA"));
        }
        let data = pixels.as_slice().map(<[u8]>::to_vec).unwrap_or_else(|_| pixels.as_array().iter().copied().collect());
        self.images.push(Image { width: shape[1] as u32, height: shape[0] as u32, pixels: data });
        Ok(self.images.len() - 1)
    }

    /// An image file (PNG or JPEG). Returns (id, width, height) in pixels.
    fn add_image_file(&mut self, path: &str) -> PyResult<(usize, u32, u32)> {
        let image = image::open(path).map_err(|e| value_error(format!("{path}: {e}")))?.to_rgba8();
        let (width, height) = image.dimensions();
        self.images.push(Image { width, height, pixels: image.into_raw() });
        Ok((self.images.len() - 1, width, height))
    }

    /// Image `image` with its center, width and height in frame units, and
    /// opacity. Returns the placement's id.
    fn add_placement(&mut self, image: usize, rect: (f32, f32, f32, f32), opacity: f32) -> PyResult<usize> {
        if image >= self.images.len() {
            return Err(value_error(format!("no image {image}")));
        }
        self.timeline.placements.push(Placement { image, rect: [rect.0, rect.1, rect.2, rect.3], opacity });
        Ok(self.timeline.placements.len() - 1)
    }

    /// A rate function sampled at evenly spaced times in [0, 1]. Returns its id.
    fn add_rate(&mut self, samples: Vec<f32>) -> PyResult<usize> {
        if samples.len() < 2 {
            return Err(value_error("a rate function needs at least 2 samples"));
        }
        self.timeline.rates.push(Rate(samples));
        Ok(self.timeline.rates.len() - 1)
    }

    /// A clip: `kind` of shapes (or placements, for "image") `a` and `b`,
    /// drawn at depth `z` from `start` until `end` (inf: for good), its
    /// progress going from 0 to 1 between `window` times through rate `rate`
    /// (None: linear); `reverse` runs it backwards.
    ///   show: a as it is; morph: a turns into b (same number of points);
    ///   create: a's curves drawn from the start; write: a's outline drawn,
    ///   then filled; image: placement a moves and fades into placement b.
    /// `layer`: the clip belongs to a fade: all clips of that layer are drawn
    /// together into a transparent layer blended over the slide with the
    /// progress as opacity (1 - progress with `fade_out`).
    #[pyo3(signature = (kind, a, b, z, start, end, window, rate = None, reverse = false, layer = None, fade_out = false))]
    #[allow(clippy::too_many_arguments)]
    fn add_clip(
        &mut self,
        kind: &str,
        a: usize,
        b: usize,
        z: f32,
        start: f64,
        end: f64,
        window: (f64, f64),
        rate: Option<usize>,
        reverse: bool,
        layer: Option<usize>,
        fade_out: bool,
    ) -> PyResult<()> {
        let kind = match kind {
            "show" => Kind::Show,
            "morph" => Kind::Morph,
            "create" => Kind::Create,
            "write" => Kind::Write,
            "image" => Kind::Image,
            _ => return Err(value_error(format!("unknown clip kind {kind:?}"))),
        };
        let count = if kind == Kind::Image { self.timeline.placements.len() } else { self.timeline.shapes.len() };
        if a >= count || b >= count {
            return Err(value_error(format!("no {} {}", if kind == Kind::Image { "placement" } else { "shape" }, a.max(b))));
        }
        let rate = match rate {
            Some(r) if r >= self.timeline.rates.len() => return Err(value_error(format!("no rate {r}"))),
            Some(r) => r,
            None => usize::MAX,
        };
        self.timeline.clips.push(Clip {
            kind,
            a,
            b,
            z,
            span: [start, end],
            window: [window.0, window.1],
            rate,
            reverse,
            layer,
            fade_out,
        });
        Ok(())
    }

    /// A live 3D view: `viewer` drawn over `rect` (center, width, height in
    /// frame units) from `start` until `end`, on top of the slide. When its
    /// step starts, `enter(viewer)` is called and the camera moves to `camera`
    /// (a camera dict, moved to over the first 0.9 s of the step), or `play`
    /// (keyframes: (seconds from `start`, state dict)) is played on the step's
    /// clock. With `opens` (another rectangle), a click on the view grows it to
    /// that rectangle and a click puts it back. With `playing` True, the trajectory plays
    /// (looping) from the step's start, from `frame` when given (entered later, as if it had
    /// started with the step); False stops it; None leaves it as it was. With `round`, only the
    /// ellipse inscribed in `rect` is drawn. With `clocked`, the trajectory's frame follows the step's clock instead
    /// (from `frame`, or 0, a frame per 33 ms, looping); the camera stays free. Not drawn by render().
    #[pyo3(signature = (viewer, rect, start, end, enter = None, camera = None, opens = None, play = None, playing = None, frame = None, round = false, clocked = false))]
    #[allow(clippy::too_many_arguments)]
    fn add_live(
        &mut self,
        viewer: Py<Viewer>,
        rect: (f32, f32, f32, f32),
        start: f64,
        end: f64,
        enter: Option<Py<PyAny>>,
        camera: Option<Py<PyDict>>,
        opens: Option<(f32, f32, f32, f32)>,
        play: Option<Vec<(f64, Py<PyDict>)>>,
        playing: Option<bool>,
        frame: Option<usize>,
        round: bool,
        clocked: bool,
    ) -> usize {
        let viewer = self.lives.viewer_index(viewer);
        self.timeline.lives.push(LiveSpan {
            viewer,
            rect: [rect.0, rect.1, rect.2, rect.3],
            span: [start, end],
            opens: opens.map(|r| [r.0, r.1, r.2, r.3]),
            round,
        });
        let clocked = clocked.then(|| frame.unwrap_or(0));
        let playing = if clocked.is_some() { Some(false) } else { playing };  // the clock moves it, not its playback
        self.lives.entries.push(Entry { enter, camera, play, playing, frame, clocked });
        self.timeline.lives.len() - 1
    }

    /// A profiler trace: boxes (n, 7) of start and duration (µs from the trace's start), row
    /// (0 at the top) and RGBA, and their labels (names; "": none), in `rows` rows, lasting
    /// `duration` µs; `groups`: (label, first row, end row) of its processes; `correlations`
    /// and `launches`: per box, the id joining a launch to what it launched (-1: none) and
    /// whether it is the launch. Returns its id.
    #[pyo3(signature = (boxes, names, rows, duration, groups = Vec::new(), correlations = Vec::new(), launches = Vec::new()))]
    #[allow(clippy::too_many_arguments)]
    fn add_trace(
        &mut self,
        boxes: PyReadonlyArray2<f32>,
        names: Vec<String>,
        rows: f32,
        duration: f32,
        groups: Vec<(String, f32, f32)>,
        correlations: Vec<i64>,
        launches: Vec<bool>,
    ) -> PyResult<usize> {
        let n = names.len();
        let (correlations, launches) =
            if correlations.is_empty() { (vec![-1; n], vec![false; n]) } else { (correlations, launches) };
        if correlations.len() != n || launches.len() != n {
            return Err(value_error("correlations, launches: one per box"));
        }
        if boxes.shape()[1] != 7 || boxes.shape()[0] == 0 || names.len() != boxes.shape()[0] {
            return Err(value_error("boxes: (n > 0, 7): start, duration, row, RGBA; a name per box"));
        }
        let boxes = boxes
            .as_array()
            .rows()
            .into_iter()
            .map(|b| TraceBox { start: b[0], duration: b[1], row: b[2], color: [b[3], b[4], b[5], b[6]] })
            .collect();
        self.timeline.traces.push(Trace { boxes, names, groups, correlations, launches, rows, duration });
        Ok(self.timeline.traces.len() - 1)
    }

    /// Trace `trace` drawn over `rect` (center, width, height in frame units) from `start`
    /// until `end`, its labels at most `text_size` frame units high, its processes' labels in
    /// `text_color` (RGBA) in a `gutter` that wide left of `rect`. In the player the wheel zooms
    /// its time axis, a drag pans it, and the box under the cursor shows its name and duration.
    #[pyo3(signature = (trace, rect, start, end, text_size, gutter = 0.0, text_color = (0.0, 0.0, 0.0, 1.0)))]
    #[allow(clippy::too_many_arguments)]
    fn add_trace_span(
        &mut self,
        trace: usize,
        rect: (f32, f32, f32, f32),
        start: f64,
        end: f64,
        text_size: f32,
        gutter: f32,
        text_color: (f32, f32, f32, f32),
    ) -> PyResult<()> {
        if trace >= self.timeline.traces.len() {
            return Err(value_error(format!("no trace {trace}")));
        }
        let rect = [rect.0, rect.1, rect.2, rect.3];
        let text_color = [text_color.0, text_color.1, text_color.2, text_color.3];
        self.timeline.trace_spans.push(TraceSpan { trace, rect, span: [start, end], text_size, gutter, text_color });
        Ok(())
    }

    /// A B-spline of `degree` the presenter edits by dragging its control points (n, 2) (frame units, y up), with
    /// `knots` (n + degree + 1, nondecreasing), from `start` until `end`: its curve and control polygon in their
    /// styles (see add_shape), `marker` (points (4 × curves, 2) around the origin, and a style) on every control
    /// point, and `joint` (the same, or None) where its pieces meet. A dragged point stays within `bounds`
    /// (x0, y0, x1, y1).
    #[pyo3(signature = (control, knots, degree, curve, polygon, marker, joint, bounds, start, end))]
    #[allow(clippy::too_many_arguments)]
    fn add_spline(
        &mut self,
        control: PyReadonlyArray2<f32>,
        knots: Vec<f32>,
        degree: usize,
        curve: PyReadonlyArray1<f32>,
        polygon: PyReadonlyArray1<f32>,
        marker: (PyReadonlyArray2<f32>, PyReadonlyArray1<f32>),
        joint: Option<(PyReadonlyArray2<f32>, PyReadonlyArray1<f32>)>,
        bounds: (f32, f32, f32, f32),
        start: f64,
        end: f64,
    ) -> PyResult<()> {
        let style = |a: &PyReadonlyArray1<f32>| -> PyResult<Style> {
            let a = a.as_slice()?;
            if ![9, 11, 12].contains(&a.len()) {
                return Err(value_error("style: fill RGBA, stroke RGBA, stroke width (and join, cap, stacked)"));
            }
            Ok(Style::from_array(a))
        };
        let shape = |(points, s): &(PyReadonlyArray2<f32>, PyReadonlyArray1<f32>)| -> PyResult<Shape> {
            Ok(Shape { points: control_points(points)?, style: style(s)? })
        };
        let array = control.as_array();
        if array.shape()[1] != 2 {
            return Err(value_error("control: (n, 2)"));
        }
        let control: Vec<[f32; 2]> = array.rows().into_iter().map(|r| [r[0], r[1]]).collect();
        if control.len() <= degree || knots.len() != control.len() + degree + 1 {
            return Err(value_error("knots: control points + degree + 1 of them, more control points than the degree"));
        }
        if knots.windows(2).any(|w| w[1] < w[0]) {
            return Err(value_error("knots: nondecreasing"));
        }
        self.timeline.splines.push(SplineSpan {
            control,
            knots,
            degree,
            curve: style(&curve)?,
            polygon: style(&polygon)?,
            marker: shape(&marker)?,
            joint: joint.as_ref().map(shape).transpose()?,
            bounds: [bounds.0, bounds.1, bounds.2, bounds.3],
            span: [start, end],
        });
        Ok(())
    }

    /// The font file (TTF or OTF) the traces' labels are written in (default: egui's).
    fn set_label_font(&mut self, path: &str) -> PyResult<()> {
        let data = std::fs::read(path).map_err(|e| value_error(format!("{path}: {e}")))?;
        self.gpu()?.1.labels.set_font(data);
        Ok(())
    }

    /// Show `window` (µs from its start) of trace `trace`, as zooming in the player would.
    fn set_trace_window(&mut self, trace: usize, window: (f32, f32)) -> PyResult<()> {
        self.gpu()?;
        let (gpu, painter) = self.gpu.as_mut().unwrap();
        painter.upload_traces(&gpu.device, &self.timeline);
        let slot = painter.trace_windows.get_mut(trace).ok_or_else(|| value_error(format!("no trace {trace}")))?;
        *slot = [window.0, window.1];
        Ok(())
    }

    /// The end of a step: the presentation pauses at `time`. `slide` numbers
    /// the slide it belongs to; `notes` are the step's notes. With `looping`, the step
    /// replays from its start until the presenter moves on. With `paused`, arriving from
    /// another slide, the step waits paused at its start (P plays).
    #[pyo3(signature = (time, slide = 0, notes = String::new(), looping = false, paused = false))]
    fn add_mark(&mut self, time: f64, slide: usize, notes: String, looping: bool, paused: bool) {
        self.timeline.marks.push(Mark { time, slide, notes, looping, paused });
    }

    /// (time, slide, notes) of each step.
    #[getter]
    fn marks(&self) -> Vec<(f64, usize, String)> {
        self.timeline.marks.iter().map(|m| (m.time, m.slide, m.notes.clone())).collect()
    }

    #[getter]
    fn duration(&self) -> f64 {
        self.timeline.duration()
    }

    #[getter]
    fn num_shapes(&self) -> usize {
        self.timeline.shapes.len()
    }

    #[getter]
    fn num_clips(&self) -> usize {
        self.timeline.clips.len()
    }

    #[getter]
    fn num_lives(&self) -> usize {
        self.timeline.lives.len()
    }

    /// The deck at `time` as an RGBA image ((height, width, 4) uint8).
    fn render<'py>(&mut self, py: Python<'py>, time: f64, width: u32, height: u32) -> PyResult<Bound<'py, PyAny>> {
        const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
        let size = (width.max(1), height.max(1));
        self.gpu()?;
        let (gpu, painter) = self.gpu.as_mut().unwrap();
        painter.hover = None; // no tooltip or launch arrows in exports
        painter.selected = None;
        let target = Offscreen::ensure(&mut self.offscreen, &gpu.device, size, FORMAT);
        painter.draw(&gpu.device, &gpu.queue, &self.timeline, &self.images, time, target.view(), FORMAT, size, &zoom::Zoom::default());
        let pixels = target.read(gpu);
        Ok(PyArray1::from_vec(py, pixels).reshape([size.1 as usize, size.0 as usize, 4])?.into_any())
    }

    /// Present the deck in a window, from step `start`; returns when it closes.
    /// screenshot: draw the end of that step into this PNG file and close.
    /// reload: reload(step) -> (deck, start) or None, called on Shift + R (and, with watch =
    /// (a file or folder, the time it was last modified in seconds since the epoch as the deck was
    /// built, the names at a folder's top not to watch), when anything watched is modified;
    /// hidden entries and __pycache__ are never watched): a rebuilt deck (another Slides) and the
    /// step to show in it, shown in the same window; None keeps this one. The rebuilt deck's
    /// contents move into this one (and this one's into it): after a reload, this object holds the
    /// rebuilt deck.
    #[pyo3(signature = (start = 0, fullscreen = false, title = None, size = (1280.0, 720.0), screenshot = None,
                        reload = None, watch = None))]
    #[allow(clippy::too_many_arguments)]
    fn play(
        &mut self,
        py: Python<'_>,
        start: usize,
        fullscreen: bool,
        title: Option<String>,
        size: (f64, f64),
        screenshot: Option<String>,
        reload: Option<Py<PyAny>>,
        watch: Option<(String, f64, Vec<String>)>,
    ) -> PyResult<()> {
        self.gpu()?;
        let title = title.unwrap_or_else(|| "slides".into());
        let options = player::Options { title, size, fullscreen, start, screenshot, reload, watch };
        let (gpu, painter) = self.gpu.as_mut().unwrap();
        player::play(py, gpu, painter, &mut self.timeline, &mut self.images, &mut self.lives, options)
    }
}

fn control_points(points: &PyReadonlyArray2<f32>) -> PyResult<Vec<[f32; 2]>> {
    let shape = points.shape();
    if shape[1] != 2 || shape[0] % 4 != 0 {
        return Err(value_error("points: (4 × curves, 2)"));
    }
    let array = points.as_array();
    Ok(array.rows().into_iter().map(|r| [r[0], r[1]]).collect())
}

/// Parse an SVG (its bytes) into {"size": (width, height), "paths": [...]},
/// each path a dict of points ((4 × curves, 2), user units, y down), fill
/// and stroke RGBA, stroke width and the ids of its enclosing groups.
#[pyfunction]
pub fn parse_svg<'py>(py: Python<'py>, data: &Bound<'py, PyBytes>) -> PyResult<Bound<'py, PyDict>> {
    let svg = svg::parse(data.as_bytes()).map_err(value_error)?;
    let paths = PyList::empty(py);
    for path in svg.paths {
        let entry = PyDict::new(py);
        let n = path.points.len();
        let flat: Vec<f32> = path.points.into_iter().flatten().collect();
        entry.set_item("points", PyArray1::from_vec(py, flat).reshape([n, 2])?)?;
        entry.set_item("fill", path.fill.to_vec())?;
        entry.set_item("stroke", path.stroke.to_vec())?;
        entry.set_item("stroke_width", path.stroke_width)?;
        entry.set_item("groups", path.groups)?;
        paths.append(entry)?;
    }
    let result = PyDict::new(py);
    result.set_item("size", (svg.size[0], svg.size[1]))?;
    result.set_item("paths", paths)?;
    Ok(result)
}

/// Width and height of an image file in pixels.
#[pyfunction]
pub fn image_size(path: &str) -> PyResult<(u32, u32)> {
    image::image_dimensions(path).map_err(|e| value_error(format!("{path}: {e}")))
}
