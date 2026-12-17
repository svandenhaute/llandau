//! Presenting a timeline in a native window.
//!
//! Keys: → space PageDown ↓ play the next step (or finish the current one),
//! ← PageUp ↑ go back one step, Shift + → ← go to the next / previous slide whole
//! (its last step), Home and End go to the first and last step,
//! R replays the step, F toggles full screen, Escape leaves full screen or
//! closes, Q closes. With a reload callback, Shift + R rebuilds the deck and shows the rebuilt
//! one in the same window (the event loop keeps running: on macOS, winit closes every window
//! when it stops); with a watched file or folder too, saving anything in it does the same. Scrolling scrubs through time, faster when scrolling fast.
//! Over a live 3D view, the mouse and some keys go to it (see `live`; ? shows them).
//! Cmd (Ctrl) + wheel or a pinch zooms the slide around the cursor (over a live
//! view: that view's camera, as before), Cmd + = - 0 zoom in, out and back to the
//! whole slide, and a drag on the slide pans it while zoomed. Over a profiler trace, the
//! wheel (Cmd or not) and a pinch zoom its time axis around the cursor, and a drag or
//! horizontal scrolling pans it. A click on a launch (cudaLaunchKernel, ...) draws arrows to
//! the GPU work it launched, on a GPU box the arrow from its launch; another click clears it.
//! On an editable spline, a press near a control point grabs it and a drag moves it (the curve
//! follows); the points stay where they were left until the deck is rebuilt.

use std::time::{Duration, Instant, UNIX_EPOCH};

use pyo3::prelude::*;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::event_loop::ControlFlow;
use winit::keyboard::{Key, ModifiersState, NamedKey};
use winit::platform::run_on_demand::EventLoopExtRunOnDemand;
use winit::window::{Fullscreen, WindowId};

use super::labels::linked_box_at;
use super::live::Lives;
use super::paint::{Image, Painter, letterbox};
use super::timeline::{Mark, Timeline, TraceSpan};
use super::zoom::Zoom;
use crate::render::{Gpu, Offscreen};
use crate::window::{self, Surface};

/// Seconds of the timeline per scrolled point (line: 20 points), before acceleration.
const SCRUB_PER_POINT: f64 = 0.004;
/// A press and release on a trace this close (pixels) is a click, not a drag.
const CLICK_SLOP: f64 = 4.0;
/// A press this close (pixels) to an editable spline's control point grabs it.
const GRAB: f32 = 24.0;
/// A paused step shows the deck this long before its mark.
const REST_BEFORE_MARK: f64 = 1e-6;
/// How often a watched file or folder is checked for changes.
const WATCH_INTERVAL: Duration = Duration::from_millis(400);

/// Seconds since the epoch at which `path` was last modified (None if it cannot be read); for a
/// folder, the latest of it and everything in it (a file added or removed changes its folder),
/// skipping hidden entries (caches, .git), __pycache__ and, at its top, the names in `ignore`
/// (the deck's own exports). As llandau.cli.latest_change.
fn modified(path: &str, ignore: &[String]) -> Option<f64> {
    fn seconds(metadata: &std::fs::Metadata) -> Option<f64> {
        let time = metadata.modified().ok()?;
        Some(time.duration_since(UNIX_EPOCH).unwrap_or_default().as_secs_f64())
    }
    fn walk(path: &std::path::Path, ignore: &[String], top: bool) -> Option<f64> {
        let metadata = std::fs::metadata(path).ok()?;
        let mut latest = seconds(&metadata)?;
        if metadata.is_dir() {
            for entry in std::fs::read_dir(path).ok()?.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.starts_with('.') || name == "__pycache__" || (top && ignore.contains(&name)) {
                    continue;
                }
                if let Some(time) = walk(&entry.path(), ignore, false) {
                    latest = latest.max(time);
                }
            }
        }
        Some(latest)
    }
    walk(std::path::Path::new(path), ignore, true)
}

pub struct Options {
    pub title: String,
    pub size: (f64, f64),
    pub fullscreen: bool,
    /// the step to start at
    pub start: usize,
    /// draw the end of the start step into this PNG file and close
    pub screenshot: Option<String>,
    /// reload(step) -> (deck, start) or None: a rebuilt deck (a Slides) and the step to show in
    /// it, for the deck at `step`; None keeps the current deck (Shift + R, or `watch`)
    pub reload: Option<Py<PyAny>>,
    /// a file or folder, the time (seconds since the epoch) it was last modified as the deck
    /// was built (see `modified`) and the names at its top not to watch: a later modification
    /// reloads
    pub watch: Option<(String, f64, Vec<String>)>,
}

/// Scripted input, for tests: LLANDAU_DRIVE names a file of commands, one per line, run in
/// order once the window is up: `move X Y` (pixels), `press`, `release`, `rpress`, `rrelease`,
/// `wheel DY`, `key K` (a character, or right, left, space, home, end, escape), `wait MS`,
/// `shot PATH` (a PNG of the window now), `reload` (as Shift + R), `quit`.
struct Driver {
    commands: Vec<String>,
    next: usize,
    due: Instant,
}

struct App<'a> {
    py: Python<'a>,
    gpu: &'a Gpu,
    painter: &'a mut Painter,
    timeline: &'a mut Timeline,
    images: &'a mut Vec<Image>,
    lives: &'a mut Lives,
    options: Options,
    modifiers: ModifiersState,
    surface: Option<Surface>,
    /// the current step: the presentation pauses at its mark
    step: usize,
    time: f64,
    /// playing towards this time, from (instant, time) when it started
    playing: Option<(Instant, f64, f64)>,
    /// paused (P): the time it was playing towards, if it was
    paused: Option<Option<f64>>,
    last_scroll: Instant,
    closing: bool,
    error: Option<PyErr>,
    driver: Option<Driver>,
    zoom: Zoom,
    cursor: (f64, f64),
    /// dragging the zoomed slide: the cursor at the last move
    panning: Option<(f64, f64)>,
    /// the trace being dragged, and where the press was: released there, it is a click
    trace_drag: Option<usize>,
    trace_press: (f64, f64),
    /// the editable spline and control point being dragged
    spline_drag: Option<(usize, usize)>,
    /// when the watched file is next checked
    next_check: Instant,
}

pub fn play(
    py: Python<'_>,
    gpu: &Gpu,
    painter: &mut Painter,
    timeline: &mut Timeline,
    images: &mut Vec<Image>,
    lives: &mut Lives,
    options: Options,
) -> PyResult<()> {
    crate::window::with_event_loop(|event_loop| {
        let start = options.start.min(timeline.marks.len().saturating_sub(1));
        let mut app = App {
            py,
            gpu,
            painter,
            timeline,
            images,
            lives,
            options,
            modifiers: ModifiersState::empty(),
            surface: None,
            step: start,
            time: 0.0,
            playing: None,
            paused: None,
            last_scroll: Instant::now(),
            closing: false,
            error: None,
            zoom: Zoom::default(),
            cursor: (0.0, 0.0),
            panning: None,
            trace_drag: None,
            trace_press: (0.0, 0.0),
            spline_drag: None,
            next_check: Instant::now() + WATCH_INTERVAL,
            driver: std::env::var("LLANDAU_DRIVE").ok().and_then(|path| {
                let text = std::fs::read_to_string(&path).ok()?;
                Some(Driver { commands: text.lines().map(String::from).collect(), next: 0, due: Instant::now() })
            }),
        };
        if start == 0 && app.options.screenshot.is_none() {
            app.play_to(app.mark(0));
        } else {
            app.time = app.mark(start);
        }
        event_loop.run_app_on_demand(&mut app).map_err(|e| crate::runtime_error(format!("window: {e}")))?;
        app.surface = None;
        app.painter.hover = None;
        app.painter.selected = None;
        match app.error.take() {
            Some(error) => Err(error),
            None => Ok(()),
        }
    })
}

impl App<'_> {
    /// Where step `step` rests: just before its mark, since at the mark itself
    /// the next slide may already have begun.
    fn mark(&self, step: usize) -> f64 {
        let time = self.timeline.marks.get(step).map(|m| m.time).unwrap_or_else(|| self.timeline.duration());
        time - REST_BEFORE_MARK
    }

    fn last_step(&self) -> usize {
        self.timeline.marks.len().saturating_sub(1)
    }

    fn play_to(&mut self, target: f64) {
        self.playing = Some((Instant::now(), self.time, target));
    }

    /// Where step `step` starts: the previous step's mark (0 for the first).
    fn step_start(&self, step: usize) -> f64 {
        if step == 0 { 0.0 } else { self.timeline.marks.get(step - 1).map_or(0.0, |m| m.time) }
    }

    fn looping(&self, step: usize) -> bool {
        self.timeline.marks.get(step).is_some_and(|m| m.looping)
    }

    fn period(&self, step: usize) -> f64 {
        self.mark(step) - self.step_start(step)
    }

    /// From a looping step to `step`: a looping step as long goes on at the same phase (what plays in both,
    /// such as a live view, carries on without a jump); any other starts from its start.
    fn leave_loop_for(&mut self, step: usize) {
        let phase = (self.time - self.step_start(self.step)).clamp(0.0, self.period(self.step));
        let same = self.looping(step) && (self.period(step) - self.period(self.step)).abs() < 1e-6;
        self.playing = None;
        self.step = step;
        self.time = self.step_start(step) + if same { phase.min(self.period(step) - 1e-9) } else { 0.0 };
        self.play_to(self.mark(step));
    }

    /// P: freeze the slide (its clock, so its animations and looping steps, and every
    /// playing live view), or let it all go on from where it stopped.
    fn toggle_pause(&mut self) {
        match self.paused.take() {
            Some(target) => {
                self.lives.pause(false);
                if let Some(target) = target {
                    self.play_to(target);
                }
            }
            None => {
                let target = self.playing.take().map(|(started, from, target)| {
                    self.time = (from + started.elapsed().as_secs_f64()).min(target);
                    target
                });
                self.lives.pause(true);
                self.paused = Some(target);
            }
        }
    }

    /// Leaving the slide (or replaying) ends a pause: what plays next plays.
    fn unpause(&mut self) {
        if self.paused.take().is_some() {
            self.lives.pause(false);
        }
    }

    fn slide_of(&self, step: usize) -> usize {
        self.timeline.marks.get(step).map_or(0, |m| m.slide)
    }

    /// A step move while paused: within the slide it stays paused (a looping step frozen
    /// at the phase it was entered at, any other shown finished, the views a step starts
    /// held as they enter); onto another slide the pause ends and it starts afresh.
    fn move_paused(&mut self, step_move: impl FnOnce(&mut Self)) {
        let slide = self.slide_of(self.step);
        match self.paused.take() {
            None => step_move(self),
            Some(held) => {
                // as if playing: the move takes the time it was playing towards into account
                if let Some(target) = held {
                    self.play_to(target);
                }
                step_move(self);
                if self.slide_of(self.step) == slide {
                    return self.freeze();
                }
                self.lives.pause(false);
            }
        }
        // onto another slide: one that starts paused waits at the start of its first step (what
        // the step plays, looping or not, then plays with P, or scrubs with the wheel)
        if self.slide_of(self.step) != slide && self.timeline.marks.get(self.step).is_some_and(|m| m.paused) {
            let target = self.playing.take().map(|(_, _, target)| target);
            self.time = self.time.max(self.step_start(self.step) + 1e-6);
            self.paused = Some(target);
        }
    }

    /// Pause where the move left it: a looping step at its phase, any other finished (the
    /// views it starts are held as they enter, in redraw).
    fn freeze(&mut self) {
        let target = self.playing.take().map(|(_, _, target)| target);
        self.paused = Some(match target {
            Some(target) if self.looping(self.step) => {
                // arriving, the clock still rests at the previous step's end: frozen there, the
                // previous step would stay on screen and the next key would skip this one
                let start = self.step_start(self.step);
                if self.time < start + 1e-6 {
                    self.time = start + 1e-6;
                }
                Some(target)
            }
            Some(target) => {
                self.time = target;
                None
            }
            None => None,
        });
    }

    fn forward(&mut self) {
        self.move_paused(Self::step_forward);
    }

    fn step_forward(&mut self) {
        if self.looping(self.step) && self.step < self.last_step() {
            // a looping step has no end to finish: on to the next step
            self.leave_loop_for(self.step + 1);
        } else if let Some((_, _, target)) = self.playing.take() {
            self.time = target; // finish the step at once
        } else if self.time < self.mark(self.step) - 1e-9 {
            self.play_to(self.mark(self.step)); // after scrubbing back
        } else if self.step < self.last_step() {
            self.step += 1;
            self.play_to(self.mark(self.step));
        }
    }

    fn back(&mut self) {
        self.move_paused(Self::step_back);
    }

    fn step_back(&mut self) {
        if self.looping(self.step) && self.step > 0 && self.looping(self.step - 1) {
            self.leave_loop_for(self.step - 1);
            return;
        }
        self.playing = None;
        self.step = self.step.saturating_sub(1);
        self.time = self.mark(self.step);
    }

    /// Shift + → ←: the next or previous slide, built up to its last step.
    fn skip_slide(&mut self, offset: isize) {
        self.jump(slide_end(&self.timeline.marks, self.step, offset));
    }

    fn jump(&mut self, step: usize) {
        self.unpause();
        self.playing = None;
        self.step = step.min(self.last_step());
        self.time = self.mark(self.step);
    }

    fn replay(&mut self) {
        self.time = if self.step == 0 { 0.0 } else { self.mark(self.step - 1) };
        self.play_to(self.mark(self.step));
    }

    fn scrub(&mut self, points: f64) {
        self.playing = None;
        let elapsed = self.last_scroll.elapsed().as_secs_f32();
        self.last_scroll = Instant::now();
        let gain = window::scroll_gain(points as f32, elapsed, false, 0) as f64;
        self.time = (self.time + points * SCRUB_PER_POINT * gain).clamp(0.0, self.timeline.duration());
        // the step whose mark is the first at or after the time
        self.step = self.timeline.marks.iter().position(|m| m.time - REST_BEFORE_MARK >= self.time - 1e-9).unwrap_or(self.last_step());
    }

    /// The editable spline's control point nearest the cursor, within GRAB pixels: (spline, point).
    fn control_under(&self) -> Option<(usize, usize)> {
        let (frame, size) = (self.timeline.frame, self.size());
        let cursor = [self.cursor.0 as f32, self.cursor.1 as f32];
        let mut best: Option<(f32, (usize, usize))> = None;
        for i in self.timeline.splines_at(self.time) {
            for (j, &point) in self.timeline.splines[i].control.iter().enumerate() {
                let [px, py] = self.zoom.pixel_of(frame, size, point);
                let distance = (px - cursor[0]).hypot(py - cursor[1]);
                if distance <= GRAB && best.is_none_or(|(d, _)| distance <= d) {
                    best = Some((distance, (i, j)));
                }
            }
        }
        best.map(|(_, at)| at)
    }

    /// The trace shown under the cursor (the one being dragged, wherever the cursor is).
    fn trace_under(&self) -> Option<TraceSpan> {
        let [x, y] = self.zoom.point_at(self.timeline.frame, self.size(), self.cursor);
        let mut shown = self.timeline.traces_at(self.time).rev().map(|i| self.timeline.trace_spans[i]);
        match self.trace_drag {
            Some(trace) => shown.find(|s| s.trace == trace),
            None => shown.find(|s| (x - s.rect[0]).abs() <= s.rect[2] / 2.0 && (y - s.rect[1]).abs() <= s.rect[3] / 2.0),
        }
    }

    /// Zoom the time axis of the trace under the cursor by `factor` around the cursor, and pan it
    /// by `pixels` (> 0: the boxes move right). Whether there is one.
    fn trace_view(&mut self, factor: f32, pixels: f32) -> bool {
        let Some(span) = self.trace_under() else { return false };
        let (frame, size) = (self.timeline.frame, self.size());
        let [cx, _, w, _] = span.rect;
        let at = ((self.zoom.point_at(frame, size, self.cursor)[0] - cx) / w + 0.5).clamp(0.0, 1.0);
        let width = w * self.zoom.scale * letterbox(frame, size)[2] / frame[0];
        let trace = &self.timeline.traces[span.trace];
        let Some(window) = self.painter.trace_windows.get_mut(span.trace) else { return false };
        *window = trace.pan(trace.zoom(*window, at, factor), -pixels / width);
        self.request_redraw();
        true
    }

    /// Scrolling by (`x`, `y`) points (`zoom`: with Cmd or Ctrl): a live view's, a trace's
    /// (zoomed, panned sideways), else the slide's zoom or its time.
    fn wheel(&mut self, x: f64, y: f64, zoom: bool) {
        let size = self.size();
        let factor = (y as f32 * 0.004).exp();
        if !self.lives.scroll(self.py, self.timeline, self.time, size, y as f32, zoom) && !self.trace_view(factor, x as f32) {
            if zoom {
                self.zoom_by(factor);
            } else {
                // scrolling down (negative) goes forward in time
                self.scrub(-y);
            }
        }
        self.request_redraw();
    }

    fn cursor_moved(&mut self, at: (f64, f64)) {
        if let Some((i, j)) = self.spline_drag {
            self.cursor = at;
            let point = self.zoom.point_at(self.timeline.frame, self.size(), at);
            let spline = &mut self.timeline.splines[i];
            spline.control[j] = spline.clamp(point);
            self.request_redraw();
        } else if self.trace_drag.is_some() {
            let dx = at.0 - self.cursor.0;
            self.cursor = at;
            self.trace_view(1.0, dx as f32);
        } else if let Some(last) = self.panning {
            let size = self.size();
            self.zoom.pan(self.timeline.frame, size, at.0 - last.0, at.1 - last.1);
            self.lives.zoom = self.zoom;
            self.panning = Some(at);
            self.cursor = at;
            self.request_redraw();
        } else {
            self.cursor = at;
            if self.lives.cursor_moved(self.py, self.timeline, self.time, self.size(), at) {
                self.request_redraw();
            }
        }
        // the box under the cursor gets a tooltip (and the one it leaves loses it)
        let over = self.trace_under().is_some();
        if over || self.painter.hover.is_some() {
            self.request_redraw();
        }
        self.painter.hover = over.then_some(at);
    }

    fn mouse_button(&mut self, pressed: bool, right: bool) {
        let shift = self.modifiers.shift_key();
        if self.lives.button(self.py, self.timeline, self.time, self.size(), pressed, right, shift) {
            self.request_redraw();
        } else if let Some(at) = self.control_under().filter(|_| pressed && !right) {
            self.spline_drag = Some(at);
        } else if let Some(span) = self.trace_under().filter(|_| pressed && !right) {
            self.trace_drag = Some(span.trace); // a drag on a trace pans its time axis
            self.trace_press = self.cursor;
        } else if !pressed && !right && self.trace_drag.is_some() {
            let moved = (self.cursor.0 - self.trace_press.0).abs().max((self.cursor.1 - self.trace_press.1).abs());
            if moved <= CLICK_SLOP {
                // a click: the launch arrows of the box clicked, or none (empty space, the same box again)
                let size = self.size();
                let painter = &mut *self.painter;
                let clicked = linked_box_at(self.timeline, &painter.trace_windows, self.time, &self.zoom, size, self.cursor);
                painter.selected = if clicked == painter.selected { None } else { clicked };
                self.request_redraw();
            }
        } else if pressed && !right && self.zoom.scale > 1.0 {
            self.panning = Some(self.cursor); // a drag on the slide pans it
        }
        if !pressed {
            self.panning = None;
            self.trace_drag = None;
            self.spline_drag = None;
        }
    }

    /// Magnify the slide by `factor` around the cursor.
    fn zoom_by(&mut self, factor: f32) {
        let size = self.size();
        self.zoom.zoom_at(self.timeline.frame, size, self.cursor, factor);
        self.lives.zoom = self.zoom;
        self.request_redraw();
    }

    fn redraw(&mut self) {
        self.lives.zoom = self.zoom;
        if let Some((started, from, target)) = self.playing {
            let time = from + started.elapsed().as_secs_f64();
            self.time = time.min(target);
            if self.time >= target {
                self.playing = None;
                let end = self.mark(self.step);
                if self.looping(self.step) && (target - end).abs() < 1e-9 {
                    // around again from the step's start, the overshoot carried over: the loop's period is
                    // exactly the step's length (a live view's playback, on the wall clock, stays in step)
                    let start = self.step_start(self.step);
                    let period = end - start;
                    if period > 0.0 {
                        self.time = start + (time - target).rem_euclid(period);
                        self.play_to(end);
                    }
                }
            }
        } else if self.paused.is_none() && self.looping(self.step) && (self.time - self.mark(self.step)).abs() < 1e-9 {
            // resting at a looping step's end (stepped back onto it): it loops again
            self.time = self.step_start(self.step);
            self.play_to(self.mark(self.step));
        }
        if let Err(error) = self.lives.enter(self.py, self.timeline, self.time) {
            self.error = Some(error);
        }
        if self.paused.is_some() {
            self.lives.pause(true); // the views a step started while paused: held as they enter
        }
        let live_moving = self.lives.animate(self.py);
        let Some(target) = self.surface.as_mut() else { return };
        let size = target.size();
        let overlay_settling = self.lives.draw(self.py, self.gpu, self.painter, self.timeline, self.time, size);
        if let Some(path) = self.options.screenshot.take() {
            let offscreen = Offscreen::with_format(&self.gpu.device, size, target.config.format);
            self.painter.draw(
                &self.gpu.device,
                &self.gpu.queue,
                self.timeline,
                self.images,
                self.time,
                offscreen.view(),
                target.config.format,
                size,
                &self.zoom,
            );
            let pixels = offscreen.read(self.gpu);
            if let Err(error) = crate::window::save_png(&path, size, target.config.format, &pixels) {
                self.error = Some(crate::runtime_error(error));
            }
            self.surface = None;
            self.closing = true;
            return;
        }
        let Some(texture) = target.acquire(&self.gpu.device) else {
            target.window.request_redraw();
            return;
        };
        let view = texture.texture.create_view(&Default::default());
        self.painter.draw(
            &self.gpu.device,
            &self.gpu.queue,
            self.timeline,
            self.images,
            self.time,
            &view,
            target.config.format,
            size,
            &self.zoom,
        );
        self.gpu.queue.present(texture);
        if self.playing.is_some() || live_moving || overlay_settling {
            target.window.request_redraw();
        }
    }

    /// A PNG of the window as it is now.
    fn snapshot(&mut self, path: &str) {
        self.lives.zoom = self.zoom;
        if let Err(error) = self.lives.enter(self.py, self.timeline, self.time) {
            self.error = Some(error);
        }
        let Some(target) = self.surface.as_ref() else { return };
        let size = target.size();
        let format = target.config.format;
        self.lives.draw(self.py, self.gpu, self.painter, self.timeline, self.time, size);
        let offscreen = Offscreen::with_format(&self.gpu.device, size, format);
        self.painter.draw(&self.gpu.device, &self.gpu.queue, self.timeline, self.images, self.time, offscreen.view(), format, size, &self.zoom);
        let pixels = offscreen.read(self.gpu);
        if let Err(error) = crate::window::save_png(path, size, format, &pixels) {
            self.error = Some(crate::runtime_error(error));
        }
    }

    /// Run the next scripted command when it is due (see Driver).
    fn drive(&mut self, event_loop: &ActiveEventLoop) {
        let Some(driver) = &mut self.driver else { return };
        if driver.next >= driver.commands.len() || self.surface.is_none() {
            return;
        }
        if Instant::now() < driver.due {
            event_loop.set_control_flow(ControlFlow::WaitUntil(driver.due));
            return;
        }
        let command = driver.commands[driver.next].clone();
        driver.next += 1;
        let words: Vec<&str> = command.split_whitespace().collect();
        let number = |i: usize| words.get(i).and_then(|w| w.parse::<f64>().ok()).unwrap_or(0.0);
        match words.first().copied() {
            Some("move") => self.cursor_moved((number(1), number(2))),
            Some(b @ ("press" | "release" | "rpress" | "rrelease")) => self.mouse_button(b.ends_with("press"), matches!(b, "rpress" | "rrelease")),
            Some("wheel") => self.wheel(0.0, number(1), false),
            Some("key") => {
                let key = match words.get(1).copied().unwrap_or("") {
                    "right" => Key::Named(NamedKey::ArrowRight),
                    "left" => Key::Named(NamedKey::ArrowLeft),
                    "space" => Key::Named(NamedKey::Space),
                    "home" => Key::Named(NamedKey::Home),
                    "end" => Key::Named(NamedKey::End),
                    "escape" => Key::Named(NamedKey::Escape),
                    c => Key::Character(c),
                };
                self.on_key(event_loop, key);
            }
            Some("wait") => {
                if let Some(driver) = &mut self.driver {
                    driver.due = Instant::now() + std::time::Duration::from_millis(number(1) as u64);
                }
            }
            Some("zoom") => self.zoom_by(number(1) as f32),
            Some("shot") => self.snapshot(words.get(1).copied().unwrap_or("shot.png")),
            Some("quit") => self.closing = true,
            Some("reload") => self.reload(),
            _ => {}
        }
        self.request_redraw();
        event_loop.set_control_flow(ControlFlow::Poll);
    }

    fn key(&mut self, event_loop: &ActiveEventLoop, event: KeyEvent) {
        if event.state != ElementState::Pressed {
            return;
        }
        self.on_key(event_loop, event.logical_key.as_ref());
    }

    fn on_key(&mut self, event_loop: &ActiveEventLoop, key: Key<&str>) {
        let Some(target) = self.surface.as_ref() else { return };
        let window = target.window.clone();
        if (self.modifiers.super_key() || self.modifiers.control_key())
            && let Key::Character(c) = key
        {
            match c {
                "=" | "+" => self.zoom_by(1.25),
                "-" | "_" => self.zoom_by(0.8),
                "0" => {
                    self.zoom = Zoom::default();
                    self.lives.zoom = self.zoom;
                    window.request_redraw();
                }
                _ => return,
            }
            return;
        }
        if let Key::Character(c) = key
            && self.options.reload.is_some()
            && self.modifiers.shift_key()
            && c.eq_ignore_ascii_case("r")
        {
            self.reload();
            return;
        }
        if let Key::Character(c) = key {
            let shift = self.modifiers.shift_key();
            if self.lives.key(self.py, self.timeline, self.time, &c.to_lowercase(), shift) {
                window.request_redraw();
                return;
            }
        }
        match key {
            Key::Named(NamedKey::ArrowRight) if self.modifiers.shift_key() => self.skip_slide(1),
            Key::Named(NamedKey::ArrowLeft) if self.modifiers.shift_key() => self.skip_slide(-1),
            Key::Named(NamedKey::ArrowRight | NamedKey::Space | NamedKey::PageDown | NamedKey::ArrowDown) => {
                self.forward()
            }
            Key::Named(NamedKey::ArrowLeft | NamedKey::PageUp | NamedKey::ArrowUp | NamedKey::Backspace) => {
                self.back()
            }
            Key::Named(NamedKey::Home) => self.jump(0),
            Key::Named(NamedKey::End) => self.jump(self.last_step()),
            Key::Named(NamedKey::Escape) => {
                if window.fullscreen().is_some() {
                    window.set_fullscreen(None);
                } else {
                    self.close(event_loop);
                    return;
                }
            }
            Key::Character(c) => match c.to_lowercase().as_str() {
                "f" => window.set_fullscreen(match window.fullscreen() {
                    Some(_) => None,
                    None => Some(Fullscreen::Borderless(None)),
                }),
                "r" => {
                    self.unpause();
                    self.replay()
                }
                "p" => self.toggle_pause(),
                "q" => {
                    self.close(event_loop);
                    return;
                }
                _ => return,
            },
            _ => return,
        }
        window.request_redraw();
    }

    fn size(&self) -> (u32, u32) {
        self.surface.as_ref().map_or((1, 1), Surface::size)
    }

    fn request_redraw(&self) {
        if let Some(target) = &self.surface {
            target.window.request_redraw();
        }
    }

    fn close(&mut self, event_loop: &ActiveEventLoop) {
        self.surface = None;
        event_loop.exit();
    }

    /// Rebuild the deck (the reload callback) and show the rebuilt one from the step it gives,
    /// at once: its timeline, images, live views and painter (the GPU state of its images and
    /// traces) swapped in for the current ones, which the rebuilt Slides object takes away. The
    /// callback failing (None, or an error, printed) keeps the current deck.
    fn reload(&mut self) {
        let Some(callback) = self.options.reload.as_ref().map(|c| c.clone_ref(self.py)) else { return };
        if let Some((path, built, ignore)) = &mut self.options.watch {
            *built = modified(path, ignore).unwrap_or(*built); // a save during the rebuild reloads again
        }
        let result = callback.call1(self.py, (self.step,)).and_then(|answer| {
            if answer.is_none(self.py) {
                return Ok(None);
            }
            let (deck, start): (Bound<'_, super::Slides>, usize) = answer.extract(self.py)?;
            let mut deck = deck.borrow_mut();
            deck.gpu()?;
            let rebuilt = &mut *deck;
            self.spline_drag = None; // its spline may be gone
            std::mem::swap(self.timeline, &mut rebuilt.timeline);
            std::mem::swap(self.images, &mut rebuilt.images);
            std::mem::swap(self.lives, &mut rebuilt.lives);
            std::mem::swap(self.painter, &mut rebuilt.gpu.as_mut().unwrap().1);
            Ok(Some(start))
        });
        match result {
            Ok(Some(start)) => {
                self.step = start.min(self.last_step());
                self.time = self.mark(self.step);
                self.playing = None;
                self.paused = None;
                self.painter.hover = None;
                self.painter.selected = None;
                self.lives.zoom = self.zoom;
            }
            Ok(None) => {}
            Err(error) => error.print(self.py),
        }
        self.request_redraw();
    }

    /// With a watched file or folder: reload once it is modified after the deck was built; checked every
    /// WATCH_INTERVAL, the event loop woken for it.
    fn watch(&mut self, event_loop: &ActiveEventLoop) {
        let Some((path, built, ignore)) = self.options.watch.clone() else { return };
        let now = Instant::now();
        if now >= self.next_check {
            if modified(&path, &ignore).is_some_and(|time| time > built) && self.surface.is_some() {
                self.reload();
            }
            self.next_check = Instant::now() + WATCH_INTERVAL;
        }
        if self.driver.is_none() {
            event_loop.set_control_flow(ControlFlow::WaitUntil(self.next_check));
        }
    }
}

impl ApplicationHandler for App<'_> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.surface.is_some() {
            return;
        }
        let options = &self.options;
        match Surface::new(event_loop, self.gpu, &options.title, options.size, false, options.fullscreen) {
            Ok(surface) => {
                surface.window.request_redraw();
                self.surface = Some(surface);
            }
            Err(error) => {
                self.error = Some(crate::runtime_error(format!("cannot open a window: {error}")));
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => self.close(event_loop),
            WindowEvent::Resized(size) => {
                if let Some(target) = self.surface.as_mut() {
                    target.resize(&self.gpu.device, size);
                }
            }
            WindowEvent::RedrawRequested => self.redraw(),
            WindowEvent::KeyboardInput { event, .. } => self.key(event_loop, event),
            WindowEvent::ModifiersChanged(modifiers) => self.modifiers = modifiers.state(),
            WindowEvent::CursorMoved { position, .. } => self.cursor_moved((position.x, position.y)),
            WindowEvent::CursorLeft { .. } => {
                if self.painter.hover.take().is_some() {
                    self.request_redraw();
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                self.mouse_button(state == ElementState::Pressed, button == MouseButton::Right)
            }
            WindowEvent::PinchGesture { delta, .. } => {
                if self.lives.pinch(self.py, self.timeline, self.time, self.size(), delta) {
                    self.request_redraw();
                } else if !self.trace_view(1.0 + delta as f32, 0.0) {
                    self.zoom_by(1.0 + delta as f32);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let (x, y) = match delta {
                    MouseScrollDelta::LineDelta(x, y) => (20.0 * x as f64, 20.0 * y as f64),
                    MouseScrollDelta::PixelDelta(p) => (p.x, p.y),
                };
                self.wheel(x, y, self.modifiers.control_key() || self.modifiers.super_key());
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.closing {
            self.close(event_loop);
            return;
        }
        self.drive(event_loop);
        self.watch(event_loop);
        // let Ctrl-C in the terminal stop the window
        if let Err(error) = self.py.check_signals() {
            self.error = Some(error);
            self.close(event_loop);
            return;
        }
        if self.playing.is_some()
            && let Some(target) = &self.surface
        {
            target.window.request_redraw();
        }
    }
}

/// The last step of the slide `offset` slides from the one of step `step` (clamped to the
/// first and last slide): that slide whole. Slides without steps do not count.
fn slide_end(marks: &[Mark], step: usize, offset: isize) -> usize {
    let Some(current) = marks.get(step).map(|m| m.slide) else { return 0 };
    let mut slides: Vec<usize> = marks.iter().map(|m| m.slide).collect();
    slides.dedup();
    let index = slides.iter().position(|&s| s == current).unwrap_or(0) as isize;
    let target = slides[(index + offset).clamp(0, slides.len() as isize - 1) as usize];
    marks.iter().rposition(|m| m.slide == target).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn marks(slides: &[usize]) -> Vec<Mark> {
        slides.iter().enumerate().map(|(i, &slide)| Mark { time: i as f64, slide, notes: String::new(), looping: false, paused: false }).collect()
    }

    #[test]
    fn shift_arrows_go_to_whole_slides() {
        // slide 0: steps 0-1, slide 1: steps 2-4, slide 3 (2 has no steps): step 5
        let marks = marks(&[0, 0, 1, 1, 1, 3]);
        assert_eq!(slide_end(&marks, 0, 1), 4); // from the first step: the next slide, built up
        assert_eq!(slide_end(&marks, 3, 1), 5);
        assert_eq!(slide_end(&marks, 5, 1), 5); // the last slide stays
        assert_eq!(slide_end(&marks, 3, -1), 1);
        assert_eq!(slide_end(&marks, 1, -1), 1); // the first slide, whole
        assert_eq!(slide_end(&[], 0, 1), 0);
    }
}
