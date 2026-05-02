//! Live wgpu viewer for the Drasta LogPolarTiled spiral.
//!
//! Keyboard:
//! - Up/Down: γ × 1.05 / 0.95
//! - Left/Right: winding k −/+ 1
//! - [ / ]   : tiled_n ∓ 1 (clamp ≥1)
//! - ; / '   : tiled_m ∓ 1 (clamp ≥1)
//! - S       : screenshot to drasta-viewer-frame.png
//! - Q / Esc : quit

use std::sync::Arc;
use std::time::{Duration, Instant};

use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

use crate::color::palette;
use crate::gpu::{RenderParams, Renderer};
use crate::nibble::{Nibble, Role};
use crate::tile::Tile;
use crate::warp::Warp;

/// Live, mutable scene controls.
struct Scene {
    gamma: f64,
    winding: i32,
    tiled_n: f64,
    tiled_m: f64,
    #[allow(dead_code)]
    seed: u64,
    width: u32,
    height: u32,
    horizontal: Nibble,
    vertical: Nibble,
}

impl Scene {
    fn default(width: u32, height: u32) -> Self {
        let seed: u64 = 7;
        let horizontal = Nibble::creature_with_role(seed, Role::Spine);
        let vertical = Nibble::creature_with_role(seed.wrapping_add(0xA5A5_A5A5), Role::Limbs);
        // Touch Tile to keep the spec link explicit; we don't actually
        // call CPU fold from here.
        let _ = Tile::new(horizontal.clone(), vertical.clone());
        Self {
            gamma: 256.0,
            winding: 1,
            tiled_n: 12.0,
            tiled_m: 8.0,
            seed,
            width,
            height,
            horizontal,
            vertical,
        }
    }

    fn build_params(&self, ssaa: u32) -> RenderParams {
        let warp = Warp::print_gallery(self.gamma, self.winding);
        let log_gamma = self.gamma.ln();
        let bg = palette::VOID;
        let bg_arr = [bg.r as f32, bg.g as f32, bg.b as f32];
        let ink = palette::INK;
        let paper = palette::PAPER;
        let edge = palette::OCHRE;

        RenderParams::from_pieces(
            (warp.c.re, warp.c.im),
            (warp.inv_c.re, warp.inv_c.im),
            (warp.z0.re, warp.z0.im),
            log_gamma,
            self.tiled_n,
            self.tiled_m,
            (0.0, 0.0),
            1.8,
            self.width,
            self.height,
            ssaa,
            bg_arr,
            [ink.r as f32, ink.g as f32, ink.b as f32],
            [paper.r as f32, paper.g as f32, paper.b as f32],
            [edge.r as f32, edge.g as f32, edge.b as f32],
            &self.horizontal,
            &self.vertical,
        )
    }
}

struct App {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    scene: Scene,
    fps_window_start: Instant,
    fps_frames: u32,
    initial_width: u32,
    initial_height: u32,
}

impl App {
    fn new(width: u32, height: u32) -> Self {
        Self {
            window: None,
            renderer: None,
            scene: Scene::default(width, height),
            fps_window_start: Instant::now(),
            fps_frames: 0,
            initial_width: width,
            initial_height: height,
        }
    }

    fn screenshot(&self) {
        let renderer = match &self.renderer {
            Some(r) => r,
            None => return,
        };
        // Use an offscreen render at the current window size — uses a
        // larger SSAA so the screenshot looks closer to the reference.
        let (w, h) = renderer.size();
        let params = self.scene.build_params(3);
        let mut params = params;
        params.width = w as f32;
        params.height = h as f32;
        let rgba = renderer.read_back_offscreen(w, h, &params);
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for chunk in rgba.chunks_exact(4) {
            rgb.extend_from_slice(&chunk[..3]);
        }
        match image::save_buffer(
            "drasta-viewer-frame.png",
            &rgb,
            w,
            h,
            image::ExtendedColorType::Rgb8,
        ) {
            Ok(_) => eprintln!("drasta: wrote drasta-viewer-frame.png ({}x{})", w, h),
            Err(e) => eprintln!("drasta: screenshot failed: {e}"),
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("drasta — live")
            .with_inner_size(PhysicalSize::new(self.initial_width, self.initial_height));
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("failed to create window"),
        );
        let renderer = Renderer::new(&window);
        self.window = Some(window);
        self.renderer = Some(renderer);
        // First frame.
        if let Some(r) = self.renderer.as_mut() {
            let (w, h) = r.size();
            self.scene.width = w;
            self.scene.height = h;
            let params = self.scene.build_params(1);
            r.update_uniforms(&params);
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _wid: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(r) = self.renderer.as_mut() {
                    r.resize(size);
                    self.scene.width = size.width;
                    self.scene.height = size.height;
                }
                if let Some(w) = self.window.as_ref() {
                    w.request_redraw();
                }
            }
            WindowEvent::KeyboardInput {
                event: KeyEvent { logical_key, state: ElementState::Pressed, repeat: _, .. },
                ..
            } => {
                let mut dirty = true;
                match logical_key.as_ref() {
                    Key::Named(NamedKey::Escape) => {
                        event_loop.exit();
                        return;
                    }
                    Key::Character("q") | Key::Character("Q") => {
                        event_loop.exit();
                        return;
                    }
                    Key::Named(NamedKey::ArrowUp) => {
                        let new_g = (self.scene.gamma * 1.05).max(1.0001);
                        if new_g.is_finite() && new_g > 0.0 {
                            self.scene.gamma = new_g;
                        }
                    }
                    Key::Named(NamedKey::ArrowDown) => {
                        let new_g = (self.scene.gamma * 0.95).max(1.0001);
                        if new_g.is_finite() && new_g > 0.0 {
                            self.scene.gamma = new_g;
                        }
                    }
                    Key::Named(NamedKey::ArrowLeft) => {
                        self.scene.winding -= 1;
                        if self.scene.gamma == 1.0 && self.scene.winding == 0 {
                            self.scene.winding = -1;
                        }
                    }
                    Key::Named(NamedKey::ArrowRight) => {
                        self.scene.winding += 1;
                    }
                    Key::Character("[") => {
                        self.scene.tiled_n = (self.scene.tiled_n - 1.0).max(1.0);
                    }
                    Key::Character("]") => {
                        self.scene.tiled_n += 1.0;
                    }
                    Key::Character(";") => {
                        self.scene.tiled_m = (self.scene.tiled_m - 1.0).max(1.0);
                    }
                    Key::Character("'") => {
                        self.scene.tiled_m += 1.0;
                    }
                    Key::Character("s") | Key::Character("S") => {
                        self.screenshot();
                        dirty = false;
                    }
                    _ => {
                        dirty = false;
                    }
                }
                if dirty {
                    eprintln!(
                        "drasta: γ={:.3} k={} n={} m={}",
                        self.scene.gamma,
                        self.scene.winding,
                        self.scene.tiled_n,
                        self.scene.tiled_m
                    );
                    if let Some(w) = self.window.as_ref() {
                        w.request_redraw();
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                if let Some(r) = self.renderer.as_mut() {
                    let (w, h) = r.size();
                    self.scene.width = w;
                    self.scene.height = h;
                    let params = self.scene.build_params(1);
                    r.update_uniforms(&params);
                    match r.render() {
                        Ok(_) => {}
                        Err(wgpu::SurfaceError::Lost) | Err(wgpu::SurfaceError::Outdated) => {
                            r.resize(PhysicalSize::new(w, h));
                        }
                        Err(e) => eprintln!("drasta: render error: {e:?}"),
                    }
                    self.fps_frames += 1;
                    let elapsed = self.fps_window_start.elapsed();
                    if elapsed >= Duration::from_secs(1) {
                        eprintln!(
                            "drasta: {:.1} fps",
                            self.fps_frames as f64 / elapsed.as_secs_f64()
                        );
                        self.fps_frames = 0;
                        self.fps_window_start = Instant::now();
                    }
                }
                if let Some(w) = self.window.as_ref() {
                    w.request_redraw();
                }
            }
            _ => {}
        }
    }
}

pub fn run(width: u32, height: u32) -> anyhow::Result<()> {
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new(width, height);
    event_loop.run_app(&mut app)?;
    Ok(())
}
