//! GPU port of the LogPolarTiled warped panel render.
//!
//! Spec source-of-truth is `src/render.rs::shade_sample` for the
//! `Sample::LogPolarTiled` arm, with `Tile::fold` (src/tile.rs),
//! `Nibble::evaluate` (src/nibble.rs) and `linear_to_srgb` (src/color.rs).
//! All math is f32 here (CPU is f64) — the parity bound is 1 LSB, not bit.
//!
//! The renderer can run either against a winit-created surface (for the
//! live viewer) or against an offscreen Texture (for headless tests).

use std::borrow::Cow;
use std::mem::size_of;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use winit::dpi::PhysicalSize;
use winit::window::Window;

use crate::nibble::Nibble;

/// Format used for headless render targets and parity readback.
/// Chosen so the readback bytes are R,G,B,A in memory order — matches
/// `Linear::to_srgb_u8`'s [r,g,b] tuple in src/color.rs.
pub const OFFSCREEN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Plain-old-data shader uniforms. Fully std140-friendly: every member
/// is at a 16-byte boundary, fourier coefficients are padded to vec4,
/// bumps are padded to vec4.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct RenderParams {
    pub c_re: f32,
    pub c_im: f32,
    pub inv_c_re: f32,
    pub inv_c_im: f32,

    pub z0_re: f32,
    pub z0_im: f32,
    pub log_gamma: f32,
    pub tiled_n: f32,

    pub tiled_m: f32,
    pub view_center_re: f32,
    pub view_center_im: f32,
    pub view_radius: f32,

    pub width: f32,
    pub height: f32,
    pub ssaa: f32,
    pub _pad0: f32,

    pub background: [f32; 4],
    pub ink: [f32; 4],
    pub paper: [f32; 4],
    pub edge: [f32; 4],

    /// 6 fourier coeffs as (a, b, 0, 0).
    pub h_fourier: [[f32; 4]; 6],
    /// 2 bumps as (center, width, amplitude, 0).
    pub h_bumps: [[f32; 4]; 2],
    pub v_fourier: [[f32; 4]; 6],
    pub v_bumps: [[f32; 4]; 2],
}

impl RenderParams {
    /// Build params from a `Nibble` pair plus scalar fields.
    /// Asserts that each nibble has exactly 6 fourier pairs and 2 bumps,
    /// matching the `Nibble::creature` spec (src/nibble.rs).
    #[allow(clippy::too_many_arguments)]
    pub fn from_pieces(
        c: (f64, f64),
        inv_c: (f64, f64),
        z0: (f64, f64),
        log_gamma: f64,
        tiled_n: f64,
        tiled_m: f64,
        view_center: (f64, f64),
        view_radius: f64,
        width: u32,
        height: u32,
        ssaa: u32,
        background: [f32; 3],
        ink: [f32; 3],
        paper: [f32; 3],
        edge: [f32; 3],
        horizontal: &Nibble,
        vertical: &Nibble,
    ) -> Self {
        assert_eq!(horizontal.fourier.len(), 6, "horizontal must have 6 fourier pairs");
        assert_eq!(horizontal.bumps.len(), 2, "horizontal must have 2 bumps");
        assert_eq!(vertical.fourier.len(), 6, "vertical must have 6 fourier pairs");
        assert_eq!(vertical.bumps.len(), 2, "vertical must have 2 bumps");

        let mut h_fourier = [[0f32; 4]; 6];
        let mut v_fourier = [[0f32; 4]; 6];
        for (i, (a, b)) in horizontal.fourier.iter().enumerate() {
            h_fourier[i] = [*a as f32, *b as f32, 0.0, 0.0];
        }
        for (i, (a, b)) in vertical.fourier.iter().enumerate() {
            v_fourier[i] = [*a as f32, *b as f32, 0.0, 0.0];
        }
        let mut h_bumps = [[0f32; 4]; 2];
        let mut v_bumps = [[0f32; 4]; 2];
        for (i, b) in horizontal.bumps.iter().enumerate() {
            h_bumps[i] = [b.center as f32, b.width as f32, b.amplitude as f32, 0.0];
        }
        for (i, b) in vertical.bumps.iter().enumerate() {
            v_bumps[i] = [b.center as f32, b.width as f32, b.amplitude as f32, 0.0];
        }
        Self {
            c_re: c.0 as f32,
            c_im: c.1 as f32,
            inv_c_re: inv_c.0 as f32,
            inv_c_im: inv_c.1 as f32,
            z0_re: z0.0 as f32,
            z0_im: z0.1 as f32,
            log_gamma: log_gamma as f32,
            tiled_n: tiled_n as f32,
            tiled_m: tiled_m as f32,
            view_center_re: view_center.0 as f32,
            view_center_im: view_center.1 as f32,
            view_radius: view_radius as f32,
            width: width as f32,
            height: height as f32,
            ssaa: ssaa.max(1) as f32,
            _pad0: 0.0,
            background: [background[0], background[1], background[2], 1.0],
            ink: [ink[0], ink[1], ink[2], 1.0],
            paper: [paper[0], paper[1], paper[2], 1.0],
            edge: [edge[0], edge[1], edge[2], 1.0],
            h_fourier,
            h_bumps,
            v_fourier,
            v_bumps,
        }
    }
}

/// Shared GPU bits: device, queue, two pipelines (one per target
/// format), uniforms. Surface format depends on the platform — Metal
/// will only hand us BGRA back from `Surface::get_capabilities`. The
/// offscreen path always uses `OFFSCREEN_FORMAT` (Rgba8Unorm) so the
/// readback bytes match `Linear::to_srgb_u8`'s R,G,B order.
struct Core {
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface_pipeline: wgpu::RenderPipeline,
    offscreen_pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl Core {
    async fn new(adapter: &wgpu::Adapter, surface_format: wgpu::TextureFormat) -> Self {
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("drasta-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::downlevel_defaults(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .expect("failed to acquire wgpu device");

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("drasta.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                "shaders/drasta.wgsl"
            ))),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("drasta-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("drasta-pl"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let make_pipeline = |label: &str, format: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };
        let surface_pipeline = make_pipeline("drasta-pipeline-surface", surface_format);
        let offscreen_pipeline = make_pipeline("drasta-pipeline-offscreen", OFFSCREEN_FORMAT);

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("drasta-uniforms"),
            size: size_of::<RenderParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("drasta-bg"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        Self {
            device,
            queue,
            surface_pipeline,
            offscreen_pipeline,
            uniform_buf,
            bind_group,
        }
    }

    fn write_uniforms(&self, params: &RenderParams) {
        self.queue
            .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(params));
    }

    fn record_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        clear: wgpu::Color,
        pipeline: &wgpu::RenderPipeline,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("drasta-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// Live, surface-backed renderer for the winit viewer.
pub struct Renderer {
    instance: wgpu::Instance,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    core: Core,
    _window: Arc<Window>,
}

impl Renderer {
    pub fn new(window: &Arc<Window>) -> Self {
        let size = window.inner_size();
        let instance = wgpu::Instance::default();
        let surface = instance
            .create_surface(window.clone())
            .expect("failed to create surface");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .expect("no compatible wgpu adapter");

        let caps = surface.get_capabilities(&adapter);
        // Prefer a non-sRGB linear format (avoid hardware sRGB so we
        // own the gamma conversion, matching the CPU's `linear_to_srgb`
        // exactly). Fall back to the first available format if the
        // backend doesn't expose any *Unorm options.
        let surface_format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .or_else(|| caps.formats.first().copied())
            .expect("surface has no formats");

        let core = pollster::block_on(Core::new(&adapter, surface_format));

        let alpha_mode = caps
            .alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Auto);
        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&core.device, &surface_config);

        Self {
            instance,
            surface,
            surface_config,
            core,
            _window: window.clone(),
        }
    }

    pub fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return;
        }
        self.surface_config.width = size.width;
        self.surface_config.height = size.height;
        self.surface.configure(&self.core.device, &self.surface_config);
    }

    pub fn update_uniforms(&mut self, params: &RenderParams) {
        self.core.write_uniforms(params);
    }

    pub fn render(&mut self) -> Result<(), wgpu::SurfaceError> {
        let frame = self.surface.get_current_texture()?;
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .core
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("drasta-encoder"),
            });
        self.core.record_pass(
            &mut encoder,
            &view,
            wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 },
            &self.core.surface_pipeline,
        );
        self.core.queue.submit(Some(encoder.finish()));
        frame.present();
        Ok(())
    }

    pub fn size(&self) -> (u32, u32) {
        (self.surface_config.width, self.surface_config.height)
    }

    /// Render the current uniform state into a CPU-side RGBA8 buffer
    /// of size `width * height * 4`. Used for screenshot dumps.
    pub fn read_back_offscreen(
        &self,
        width: u32,
        height: u32,
        params: &RenderParams,
    ) -> Vec<u8> {
        offscreen_render(&self.core, width, height, params)
    }

    pub fn instance(&self) -> &wgpu::Instance {
        &self.instance
    }
}

/// Offscreen, headless renderer for tests.
pub struct HeadlessRenderer {
    core: Core,
}

impl HeadlessRenderer {
    pub fn new() -> Option<Self> {
        let instance = wgpu::Instance::default();
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            }))?;
        // Surface format is unused on the headless path but Core needs
        // some format for its surface_pipeline. Use OFFSCREEN_FORMAT.
        let core = pollster::block_on(Core::new(&adapter, OFFSCREEN_FORMAT));
        Some(Self { core })
    }

    pub fn render(&self, width: u32, height: u32, params: &RenderParams) -> Vec<u8> {
        offscreen_render(&self.core, width, height, params)
    }
}

/// Offscreen render → tightly-packed RGBA8 (width*height*4 bytes).
fn offscreen_render(core: &Core, width: u32, height: u32, params: &RenderParams) -> Vec<u8> {
    core.write_uniforms(params);

    let texture = core.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("drasta-offscreen"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: OFFSCREEN_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

    // wgpu requires bytes_per_row aligned to 256.
    const ALIGN: u32 = 256;
    let unaligned_bpr = width * 4;
    let padded_bpr = unaligned_bpr.div_ceil(ALIGN) * ALIGN;
    let staging_size = (padded_bpr * height) as u64;
    let staging = core.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("drasta-offscreen-staging"),
        size: staging_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = core.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("drasta-offscreen-encoder"),
    });
    core.record_pass(
        &mut encoder,
        &view,
        wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 },
        &core.offscreen_pipeline,
    );
    encoder.copy_texture_to_buffer(
        wgpu::ImageCopyTexture {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::ImageCopyBuffer {
            buffer: &staging,
            layout: wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    core.queue.submit(Some(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    core.device.poll(wgpu::Maintain::Wait);
    rx.recv().expect("map_async channel").expect("map_async");
    let data = slice.get_mapped_range();

    let mut out = vec![0u8; (width * height * 4) as usize];
    for y in 0..height {
        let src_off = (y * padded_bpr) as usize;
        let dst_off = (y * width * 4) as usize;
        let row = (width * 4) as usize;
        out[dst_off..dst_off + row].copy_from_slice(&data[src_off..src_off + row]);
    }
    drop(data);
    staging.unmap();
    out
}
