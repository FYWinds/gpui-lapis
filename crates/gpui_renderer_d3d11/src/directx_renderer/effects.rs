//! Effect layers and application shaders.
//!
//! Before the window's pass, each effect layer's subtree is drawn into a pooled
//! texture of its own, inner layers first, and blurred if the effect asks for
//! it. That can't happen in the middle of another pass, which would have its
//! instance buffers overwritten. Passes then composite each layer at its place
//! in the drawing order; layers that read their backdrop copy the target's
//! pixels at that point.

use std::{
    collections::{HashMap, VecDeque},
    ops::Range,
    slice,
    sync::{Arc, LazyLock, Mutex, OnceLock},
    time::{Duration, Instant},
};

use anyhow::{Context as _, Result};
use gpui::{
    BlendMode, Bounds, CustomShader, EffectContent, EffectLayer, MAX_GLASS_SHAPES, PaintBackdrop,
    PaintShader, ProbeId, Rgba, ScaledPixels, Scene, quad_depth_scale,
};
use windows::{
    Win32::Graphics::{
        Direct3D::{
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
            Fxc::{D3DCOMPILE_OPTIMIZATION_LEVEL3, D3DCompile},
            ID3DBlob,
        },
        Direct3D11::{
            D3D11_BIND_DEPTH_STENCIL, D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE,
            D3D11_BLEND_DESC, D3D11_BLEND_INV_SRC_ALPHA, D3D11_BLEND_ONE, D3D11_BLEND_OP_ADD,
            D3D11_BLEND_ZERO, D3D11_BOX, D3D11_CLEAR_DEPTH, D3D11_COLOR_WRITE_ENABLE_ALL,
            D3D11_CPU_ACCESS_READ, D3D11_DEPTH_WRITE_MASK_ZERO, D3D11_MAP_FLAG_DO_NOT_WAIT,
            D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
            D3D11_USAGE_STAGING, D3D11_VIEWPORT, ID3D11BlendState, ID3D11Buffer,
            ID3D11DepthStencilState, ID3D11DepthStencilView, ID3D11Device, ID3D11DeviceContext,
            ID3D11PixelShader, ID3D11RenderTargetView, ID3D11ShaderResourceView, ID3D11Texture2D,
            ID3D11VertexShader,
        },
        Dxgi::{
            Common::{DXGI_FORMAT_D32_FLOAT, DXGI_SAMPLE_DESC},
            DXGI_ERROR_WAS_STILL_DRAWING, IDXGIDevice3,
        },
    },
    core::{Interface, PCSTR},
};

use super::{
    D3D11Renderer, PassTarget, RENDER_TARGET_FORMAT, create_blend_state, create_constant_buffer,
    create_depth_stencil_state, create_fragment_shader, create_vertex_shader,
    shader_resources::{ShaderModule, ShaderStage, shader_bytes},
    update_buffer,
};

/// Blurs narrower than this, in pixels, are not drawn.
const MIN_SIGMA: f32 = 0.2;
/// The widest blur drawn at a texture's resolution; wider ones are drawn on a
/// texture halved until they fit, which [`BlurParams::taps`] has room for.
const MAX_PASS_SIGMA: f32 = 4.0;
/// Variance, in squared source texels, that a [1 3 3 1] tent downsample adds.
const TENT_VARIANCE: f32 = 0.75;
/// Variance, in squared texels, that magnifying through a cubic B-spline adds.
const BSPLINE_VARIANCE: f32 = 1.0 / 3.0;
/// Pooled textures grow in steps of this many pixels, so that layers whose
/// size changes a little from frame to frame keep their texture.
const POOL_GRANULARITY: u32 = 64;
/// How long a pooled texture that frames stopped using is kept for the next
/// frame that needs one like it.
const POOL_IDLE_LIFETIME: Duration = Duration::from_secs(2);

const COMPOSITE_OVER: u32 = 0;
const COMPOSITE_BACKDROP: u32 = 1;
const COMPOSITE_BLEND: u32 = 2;
// Bits of `CompositeParams::smooth`, as in shaders.hlsl.
const SMOOTH_LAYER: u32 = 1;
const SMOOTH_GLOW: u32 = 2;
const SMOOTH_BACKDROP: u32 = 4;
const SMOOTH_EDGE: u32 = 8;
// `BlurParams::mode`, as in shaders.hlsl.
const BLUR_GAUSSIAN: u32 = 0;
const BLUR_DOWNSAMPLE: u32 = 1;
const BLUR_PROBE: u32 = 2;
/// Backdrop probes measured in a frame; more are ignored.
const PROBE_SLOTS: usize = 16;
/// Measured frames whose readings may be on their way from the GPU at a time.
const PROBE_READBACKS: usize = 3;

impl PassTarget {
    /// The window coordinates the target covers.
    fn bounds(&self) -> Bounds<ScaledPixels> {
        Bounds::new(
            gpui::point(ScaledPixels(self.origin[0]), ScaledPixels(self.origin[1])),
            gpui::size(
                ScaledPixels(self.size[0] as f32),
                ScaledPixels(self.size[1] as f32),
            ),
        )
    }
}

/// Which opaque quads a pass has drawn.
///
/// Opaque quads are drawn ahead of everything else, but those painted after a
/// layer that reads its backdrop would show up in it, so they wait until it
/// is composited.
pub(super) struct OpaqueQuads {
    drawn: usize,
    /// For each layer reading its backdrop, how many quads come before it.
    limits: Vec<usize>,
    next_limit: usize,
}

impl OpaqueQuads {
    pub(super) fn new(root: &Scene, scene: &Scene) -> Self {
        let contents = root.effect_contents();
        let limits = scene
            .effects
            .iter()
            .filter(|layer| contents[layer.content].effect.reads_backdrop())
            .map(|layer| {
                scene
                    .quads
                    .partition_point(|quad| quad.order <= layer.order)
            })
            .collect();
        Self {
            drawn: 0,
            limits,
            next_limit: 0,
        }
    }

    /// The quads to draw before the next layer that reads its backdrop, or all
    /// that are left.
    pub(super) fn next_range(&mut self, quad_count: usize) -> Range<usize> {
        let end = self
            .limits
            .get(self.next_limit)
            .copied()
            .unwrap_or(quad_count);
        self.next_limit += 1;
        let range = self.drawn..end.max(self.drawn);
        self.drawn = range.end;
        range
    }
}

pub(super) struct EffectRenderer {
    composite_vertex: ID3D11VertexShader,
    composite_fragment: ID3D11PixelShader,
    blur_vertex: ID3D11VertexShader,
    blur_fragment: ID3D11PixelShader,
    composite_params: Option<ID3D11Buffer>,
    blur_params: Option<ID3D11Buffer>,
    shader_params: Option<ID3D11Buffer>,
    premultiplied_blend: ID3D11BlendState,
    straight_blend: ID3D11BlendState,
    replace_blend: ID3D11BlendState,
    depth_test: ID3D11DepthStencilState,
    /// Created when a frame first has an application shader; `None` if that failed.
    shader_vertex: Option<Option<ID3D11VertexShader>>,
    /// By shader id; `None` for sources that don't compile.
    shader_fragments: HashMap<u64, Option<ID3D11PixelShader>>,
    pool: TexturePool,
    /// The textures of each effect content of the frame.
    layers: Vec<Option<PreparedLayer>>,
    probes: Probes,
}

/// Backdrop probes. Each measures into one pixel of a row, which is copied at
/// the end of the frame to a texture the CPU reads once the GPU got there.
#[derive(Default)]
struct Probes {
    row: Option<ProbeRow>,
    /// The frame's probes, by pixel.
    ids: Vec<ProbeId>,
    /// Copies the GPU may still be working on, oldest first.
    pending: VecDeque<ProbeReadback>,
    free: Vec<ProbeReadback>,
}

struct ProbeRow {
    texture: ID3D11Texture2D,
    view: ID3D11RenderTargetView,
}

struct ProbeReadback {
    staging: ID3D11Texture2D,
    /// The probes measured, by pixel.
    ids: Vec<ProbeId>,
}

const PROBE_ROW_DESC: D3D11_TEXTURE2D_DESC = D3D11_TEXTURE2D_DESC {
    Width: PROBE_SLOTS as u32,
    Height: 1,
    MipLevels: 1,
    ArraySize: 1,
    Format: RENDER_TARGET_FORMAT,
    SampleDesc: DXGI_SAMPLE_DESC {
        Count: 1,
        Quality: 0,
    },
    Usage: D3D11_USAGE_DEFAULT,
    BindFlags: D3D11_BIND_RENDER_TARGET.0 as u32,
    CPUAccessFlags: 0,
    MiscFlags: 0,
};

impl ProbeRow {
    fn new(device: &ID3D11Device) -> Result<Self> {
        let mut texture = None;
        let mut view = None;
        // SAFETY: the description is valid, and the calls only write to the
        // options passed to them.
        unsafe {
            device.CreateTexture2D(&PROBE_ROW_DESC, None, Some(&mut texture))?;
            let texture = texture.as_ref().context("creating the probe texture")?;
            device.CreateRenderTargetView(texture, None, Some(&mut view))?;
        }
        Ok(Self {
            texture: texture.context("creating the probe texture")?,
            view: view.context("creating the probe view")?,
        })
    }
}

impl ProbeReadback {
    fn new(device: &ID3D11Device) -> Result<Self> {
        let desc = D3D11_TEXTURE2D_DESC {
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            ..PROBE_ROW_DESC
        };
        let mut staging = None;
        // SAFETY: as in `ProbeRow::new`.
        unsafe { device.CreateTexture2D(&desc, None, Some(&mut staging))? };
        Ok(Self {
            staging: staging.context("creating a probe staging texture")?,
            ids: Vec::new(),
        })
    }

    /// The measurements, or `None` while the GPU isn't done with them.
    fn read(&self, context: &ID3D11DeviceContext) -> Result<Option<[f32; PROBE_SLOTS]>> {
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        // SAFETY: `staging` is a staging texture that isn't mapped.
        let result = unsafe {
            context.Map(
                &self.staging,
                0,
                D3D11_MAP_READ,
                D3D11_MAP_FLAG_DO_NOT_WAIT.0 as u32,
                Some(&mut mapped),
            )
        };
        match result {
            Err(error) if error.code() == DXGI_ERROR_WAS_STILL_DRAWING => return Ok(None),
            result => result.context("reading backdrop probes")?,
        }
        // SAFETY: the mapping holds a row of `PROBE_SLOTS` four byte pixels
        // until it is unmapped.
        let luminances = unsafe {
            let pixels = &*mapped.pData.cast::<[[u8; 4]; PROBE_SLOTS]>();
            // All three color channels hold the luminance.
            let luminances = pixels.map(|pixel| f32::from(pixel[1]) / 255.0);
            context.Unmap(&self.staging, 0);
            luminances
        };
        Ok(Some(luminances))
    }
}

/// An effect layer's textures, by pool index.
#[derive(Clone, Copy)]
struct PreparedLayer {
    sharp: Option<usize>,
    blurred: Option<Blurred>,
    glow: Option<Blurred>,
}

/// A texture holding a blurred image at `1 / downscale` of its resolution.
#[derive(Clone, Copy)]
struct Blurred {
    texture: usize,
    size: [u32; 2],
    downscale: f32,
}

/// A copy of what is behind a layer, and for a glass edge that is less
/// blurred, a second one from the same origin.
#[derive(Clone, Copy)]
struct Backdrop {
    image: Blurred,
    edge: Option<Blurred>,
    origin: [f32; 2],
}

enum BlurPass {
    /// Halves the source with a [1 3 3 1] tent on each axis.
    Downsample,
    /// A Gaussian along `axis` at the source's resolution.
    Gaussian { axis: [f32; 2], sigma: f32 },
}

impl EffectRenderer {
    pub(super) fn new(device: &ID3D11Device) -> Result<Self> {
        let module = |module, stage| shader_bytes(module, stage);
        Ok(Self {
            composite_vertex: create_vertex_shader(
                device,
                module(ShaderModule::EffectComposite, ShaderStage::Vertex)?,
            )?,
            composite_fragment: create_fragment_shader(
                device,
                module(ShaderModule::EffectComposite, ShaderStage::Fragment)?,
            )?,
            blur_vertex: create_vertex_shader(
                device,
                module(ShaderModule::EffectBlur, ShaderStage::Vertex)?,
            )?,
            blur_fragment: create_fragment_shader(
                device,
                module(ShaderModule::EffectBlur, ShaderStage::Fragment)?,
            )?,
            composite_params: create_constant_buffer::<CompositeParams>(device)?,
            blur_params: create_constant_buffer::<BlurParams>(device)?,
            shader_params: create_constant_buffer::<ShaderParams>(device)?,
            premultiplied_blend: premultiplied_blend_state(device, true)?,
            straight_blend: create_blend_state(device)?,
            replace_blend: premultiplied_blend_state(device, false)?,
            depth_test: create_depth_stencil_state(device, D3D11_DEPTH_WRITE_MASK_ZERO)?,
            shader_vertex: None,
            shader_fragments: HashMap::default(),
            pool: TexturePool::default(),
            layers: Vec::new(),
            probes: Probes::default(),
        })
    }

    fn shader_vertex(&mut self, device: &ID3D11Device) -> Option<ID3D11VertexShader> {
        self.shader_vertex
            .get_or_insert_with(|| {
                create_vertex_shader(device, SHADER_VERTEX_BYTES.as_ref()?)
                    .inspect_err(|error| log::error!("creating the shader vertex stage: {error:#}"))
                    .ok()
            })
            .clone()
    }

    fn shader_fragment(
        &mut self,
        device: &ID3D11Device,
        shader: &CustomShader,
    ) -> Option<ID3D11PixelShader> {
        self.shader_fragments
            .entry(shader.id())
            .or_insert_with(|| {
                let bytes = shader_fragment_bytes(shader);
                create_fragment_shader(device, bytes.get()?.as_ref()?)
                    .inspect_err(|error| log::error!("creating an application shader: {error:#}"))
                    .ok()
            })
            .clone()
    }
}

impl D3D11Renderer {
    /// Binds the constant buffers for the frame. Layer passes run before
    /// `pre_draw`, so the global and batch buffers are bound here too.
    pub(super) fn begin_effects(&mut self, root: &Scene) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let globals = [
            self.globals.global_params_buffer.clone(),
            self.globals.batch_params_buffer.clone(),
        ];
        let buffers = [
            self.effects.composite_params.clone(),
            self.effects.blur_params.clone(),
            self.effects.shader_params.clone(),
        ];
        unsafe {
            devices
                .device_context
                .VSSetConstantBuffers(0, Some(&globals));
            devices
                .device_context
                .PSSetConstantBuffers(0, Some(&globals[..1]));
            devices
                .device_context
                .VSSetConstantBuffers(2, Some(&buffers));
            devices
                .device_context
                .PSSetConstantBuffers(2, Some(&buffers));
        }
        self.effects.pool.begin_frame(Instant::now());
        self.effects.layers.clear();
        self.effects
            .layers
            .resize(root.effect_contents().len(), None);
        self.effects.probes.ids.clear();
        Ok(())
    }

    /// Draws each effect layer's subtree into its texture, inner layers first.
    pub(super) fn render_effect_contents(&mut self, root: &Scene) -> Result<()> {
        for index in 0..root.effect_contents().len() {
            self.render_effect_content(root, index)?;
        }
        Ok(())
    }

    fn render_effect_content(&mut self, root: &Scene, index: usize) -> Result<()> {
        let content = &root.effect_contents()[index];
        let bounds = content.texture_bounds;
        if bounds.is_empty() {
            return Ok(());
        }
        let size = [bounds.size.width.0 as u32, bounds.size.height.0 as u32];
        let sharp = self.acquire(size, true)?;
        let target = self
            .effects
            .pool
            .target(sharp, [bounds.origin.x.0, bounds.origin.y.0], size);
        let depth_scale = quad_depth_scale(content.scene.quads.len());
        self.write_global_params([size[0] as f32, size[1] as f32], target.origin, depth_scale)?;
        let devices = self.devices.as_ref().context("devices missing")?;
        unsafe {
            devices.device_context.OMSetRenderTargets(
                Some(slice::from_ref(&target.render_target_view)),
                target.depth_stencil_view.as_ref(),
            );
            if let Some(view) = &target.depth_stencil_view {
                devices
                    .device_context
                    .ClearDepthStencilView(view, D3D11_CLEAR_DEPTH.0, 0.0, 0);
            }
        }
        self.draw_scene(root, &content.scene, &target)?;

        let effect = &content.effect;
        let sharp_image = Blurred {
            texture: sharp,
            size,
            downscale: 1.0,
        };
        let blurred = (effect.blur.0 > MIN_SIGMA)
            .then(|| self.blur(sharp_image, effect.blur.0, false))
            .transpose()?;
        let glow = effect
            .glow
            .map(|glow| self.blur(sharp_image, glow.blur.0, false))
            .transpose()?;
        let is_sharp = |image: Option<Blurred>| image.is_some_and(|image| image.texture == sharp);
        if blurred.is_some() && !is_sharp(blurred) && !is_sharp(glow) {
            self.effects.pool.release(sharp);
        }
        self.effects.layers[index] = Some(PreparedLayer {
            sharp: blurred.is_none().then_some(sharp),
            blurred,
            glow,
        });
        Ok(())
    }

    /// Composites `layers` into `target`, which the pass draws into.
    pub(super) fn draw_effects(
        &mut self,
        root: &Scene,
        scene: &Scene,
        layers: &[EffectLayer],
        target: &PassTarget,
        opaque: &mut OpaqueQuads,
    ) -> Result<()> {
        for layer in layers {
            let content = &root.effect_contents()[layer.content];
            let effect = &content.effect;

            if let Some(backdrop) = effect.backdrop {
                let read = effect.transformed_bounds().dilate(backdrop.read_spread());
                let edge_sigma = backdrop.edge_blur.map(|blur| blur.0);
                if let Some(copy) = self.read_backdrop(target, read, backdrop.blur.0, edge_sigma)? {
                    if let Some(id) = backdrop.probe {
                        self.measure_probe(id, &copy, effect.transformed_bounds(), target)?;
                    }
                    let pool = &self.effects.pool;
                    let mut params = CompositeParams::new(layer, content);
                    params.mode = COMPOSITE_BACKDROP;
                    // The shadow is drawn around the bounds.
                    params.rect = rect(effect.bounds.dilate(backdrop.shadow_spread()));
                    params.set_clip(effect.bounds, backdrop.corner_radii);
                    params.set_material(&backdrop);
                    params.set_backdrop(&copy, pool.size(copy.image.texture));
                    let mut textures = [None, None, None, pool.view(copy.image.texture), None];
                    if let Some(edge) = &copy.edge {
                        params.set_edge(edge, pool.size(edge.texture));
                        textures[4] = pool.view(edge.texture);
                    }
                    self.composite(&params, textures)?;
                    self.release_backdrop(copy);
                }
            }

            if let Some(prepared) = self.effects.layers[layer.content] {
                let backdrop = match effect.blend {
                    BlendMode::Normal => None,
                    _ => self.read_backdrop(target, effect.transformed_bounds(), 0.0, None)?,
                };
                let pool = &self.effects.pool;
                let mut params = CompositeParams::new(layer, content);
                let mut textures = [None, None, None, None, None];
                if let Some(sharp) = prepared.sharp {
                    params.set_sharp(pool.size(sharp));
                    textures[0] = pool.view(sharp);
                }
                if let Some(image) = prepared.blurred {
                    params.set_blurred(&image, pool.size(image.texture));
                    textures[1] = pool.view(image.texture);
                }
                if let Some(image) = prepared.glow {
                    params.set_glow(&image, pool.size(image.texture));
                    textures[2] = pool.view(image.texture);
                }
                if let Some(copy) = &backdrop {
                    params.mode = COMPOSITE_BLEND;
                    params.set_backdrop(copy, pool.size(copy.image.texture));
                    textures[3] = pool.view(copy.image.texture);
                }
                self.composite(&params, textures)?;
                if let Some(copy) = backdrop {
                    self.release_backdrop(copy);
                }
            }

            if effect.reads_backdrop() {
                let range = opaque.next_range(scene.quads.len());
                self.draw_opaque_quads(range)?;
                self.restore_pass(target)?;
            }
        }
        Ok(())
    }

    /// Fills each quad of `shaders` with its application shader.
    pub(super) fn draw_shaders(&mut self, shaders: &[PaintShader]) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let (device, context) = (&devices.device, &devices.device_context);
        let Some(vertex) = self.effects.shader_vertex(device) else {
            return Ok(());
        };
        for shader in shaders {
            let Some(fragment) = self.effects.shader_fragment(device, &shader.shader) else {
                continue;
            };
            let params = ShaderParams {
                bounds: rect(shader.bounds),
                content_mask: rect(shader.content_mask.bounds),
                corner_radii: [
                    shader.corner_radii.top_left.0,
                    shader.corner_radii.top_right.0,
                    shader.corner_radii.bottom_right.0,
                    shader.corner_radii.bottom_left.0,
                ],
                time: shader.time,
                opacity: shader.opacity,
                pad: [0.0; 2],
                params: shader.params,
            };
            update_buffer(
                context,
                self.effects
                    .shader_params
                    .as_ref()
                    .context("shader params missing")?,
                slice::from_ref(&params),
            )?;
            unsafe {
                context.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                context.VSSetShader(&vertex, None);
                context.PSSetShader(&fragment, None);
                context.OMSetBlendState(&self.effects.straight_blend, None, 0xFFFFFFFF);
                context.OMSetDepthStencilState(&self.effects.depth_test, 0);
                context.Draw(4, 0);
            }
        }
        Ok(())
    }

    /// Draws with layer colors, which are premultiplied.
    fn composite(
        &self,
        params: &CompositeParams,
        textures: [Option<ID3D11ShaderResourceView>; 5],
    ) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let context = &devices.device_context;
        update_buffer(
            context,
            self.effects
                .composite_params
                .as_ref()
                .context("composite params missing")?,
            slice::from_ref(params),
        )?;
        unsafe {
            context.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
            context.VSSetShader(&self.effects.composite_vertex, None);
            context.PSSetShader(&self.effects.composite_fragment, None);
            context.PSSetSamplers(0, Some(slice::from_ref(&self.globals.sampler)));
            context.PSSetShaderResources(4, Some(&textures));
            context.OMSetBlendState(&self.effects.premultiplied_blend, None, 0xFFFFFFFF);
            context.OMSetDepthStencilState(&self.effects.depth_test, 0);
            context.Draw(4, 0);
            context.PSSetShaderResources(4, Some(&[None, None, None, None, None]));
        }
        Ok(())
    }

    /// Copies the part of `target` under `read`, blurred with `sigma`, and
    /// with `edge_sigma` a second time for a glass edge.
    fn read_backdrop(
        &mut self,
        target: &PassTarget,
        read: Bounds<ScaledPixels>,
        sigma: f32,
        edge_sigma: Option<f32>,
    ) -> Result<Option<Backdrop>> {
        let read = read.intersect(&target.bounds());
        let left = (read.origin.x.0.floor() - target.origin[0]).max(0.0) as u32;
        let top = (read.origin.y.0.floor() - target.origin[1]).max(0.0) as u32;
        let right = ((read.origin.x.0 + read.size.width.0).ceil() - target.origin[0]) as u32;
        let bottom = ((read.origin.y.0 + read.size.height.0).ceil() - target.origin[1]) as u32;
        let right = right.min(target.size[0]);
        let bottom = bottom.min(target.size[1]);
        if right <= left || bottom <= top {
            return Ok(None);
        }
        let size = [right - left, bottom - top];
        let copy = self.acquire(size, false)?;
        let devices = self.devices.as_ref().context("devices missing")?;
        let source_box = D3D11_BOX {
            left,
            top,
            front: 0,
            right,
            bottom,
            back: 1,
        };
        unsafe {
            devices.device_context.CopySubresourceRegion(
                &self.effects.pool.textures[copy].texture,
                0,
                0,
                0,
                0,
                &target.texture,
                0,
                Some(&source_box),
            );
        }
        let copy = Blurred {
            texture: copy,
            size,
            downscale: 1.0,
        };
        let edge = match edge_sigma {
            Some(sigma) => Some(self.blur(copy, sigma, false)?),
            None => None,
        };
        // The edge may be the copy itself, which must then stay.
        let keep_copy = edge.is_some_and(|edge| edge.texture == copy.texture);
        let image = self.blur(copy, sigma, !keep_copy)?;
        self.restore_pass(target)?;
        Ok(Some(Backdrop {
            image,
            edge,
            origin: [
                target.origin[0] + left as f32,
                target.origin[1] + top as f32,
            ],
        }))
    }

    fn release_backdrop(&mut self, backdrop: Backdrop) {
        self.effects.pool.release(backdrop.image.texture);
        if let Some(edge) = backdrop.edge {
            self.effects.pool.release(edge.texture);
        }
    }

    /// Measures the mean luminance of `backdrop` under `bounds` into the
    /// frame's next probe pixel.
    fn measure_probe(
        &mut self,
        id: ProbeId,
        backdrop: &Backdrop,
        bounds: Bounds<ScaledPixels>,
        target: &PassTarget,
    ) -> Result<()> {
        let slot = self.effects.probes.ids.len();
        if slot >= PROBE_SLOTS {
            return Ok(());
        }
        let view = match &self.effects.probes.row {
            Some(row) => row.view.clone(),
            None => {
                let devices = self.devices.as_ref().context("devices missing")?;
                let row = ProbeRow::new(&devices.device)?;
                self.effects.probes.row.insert(row).view.clone()
            }
        };
        let image = &backdrop.image;
        let [width, height] = self.effects.pool.size(image.texture);
        let scale = [
            1.0 / (width as f32 * image.downscale),
            1.0 / (height as f32 * image.downscale),
        ];
        let params = BlurParams {
            step: [
                (bounds.origin.x.0 - backdrop.origin[0]) * scale[0],
                (bounds.origin.y.0 - backdrop.origin[1]) * scale[1],
            ],
            source_scale: [
                bounds.size.width.0 * scale[0],
                bounds.size.height.0 * scale[1],
            ],
            source_max: [
                (image.size[0] as f32 - 0.5) / width as f32,
                (image.size[1] as f32 - 0.5) / height as f32,
            ],
            mode: BLUR_PROBE,
            ..BlurParams::default()
        };
        let viewport = D3D11_VIEWPORT {
            TopLeftX: slot as f32,
            TopLeftY: 0.0,
            Width: 1.0,
            Height: 1.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        self.draw_blur(&params, &view, viewport, image.texture)?;
        self.effects.probes.ids.push(id);
        self.restore_pass(target)
    }

    /// Queues the copy of the frame's probe measurements to the CPU.
    pub(super) fn queue_probes(&mut self) -> Result<()> {
        let probes = &mut self.effects.probes;
        let (Some(row), false) = (&probes.row, probes.ids.is_empty()) else {
            return Ok(());
        };
        let devices = self.devices.as_ref().context("devices missing")?;
        // With every readback on its way, the newest is overwritten: what the
        // last frame measured has to arrive even if no frame follows.
        let readback = if probes.pending.len() < PROBE_READBACKS {
            probes.free.pop()
        } else {
            probes.pending.pop_back()
        };
        let mut readback = match readback {
            Some(readback) => readback,
            None => ProbeReadback::new(&devices.device)?,
        };
        // SAFETY: both textures are of the same size and format, on this device.
        unsafe {
            devices
                .device_context
                .CopyResource(&readback.staging, &row.texture)
        };
        std::mem::swap(&mut readback.ids, &mut probes.ids);
        probes.pending.push_back(readback);
        Ok(())
    }

    /// Takes the probe measurements the GPU has finished since the last call,
    /// oldest first, without waiting for the others.
    pub(crate) fn take_backdrop_readings(&mut self) -> Vec<(ProbeId, f32)> {
        let mut readings = Vec::new();
        let probes = &mut self.effects.probes;
        let Some(devices) = &self.devices else {
            return readings;
        };
        while let Some(readback) = probes.pending.front() {
            match readback.read(&devices.device_context) {
                Ok(None) => break,
                Ok(Some(luminances)) => {
                    readings.extend(readback.ids.iter().copied().zip(luminances));
                }
                // The device was lost: what replaces it measures again.
                Err(error) => log::error!("{error:#}"),
            }
            probes.free.extend(probes.pending.pop_front());
        }
        readings
    }

    /// Drops the effect textures that frames stopped using a while ago. Called
    /// also when nothing is drawn, which is when a page with effects was left.
    pub(crate) fn trim_effect_textures(&mut self) {
        if !self.effects.pool.trim(Instant::now()) || self.check_device().is_err() {
            return;
        }
        if self.effects.pool.textures.is_empty() {
            self.return_released_memory();
        } else if let Some(devices) = &self.devices {
            // SAFETY: a context can be flushed at any time.
            unsafe { devices.device_context.Flush() };
        }
    }

    /// Drops all effect textures, for a window that can't be seen. Its next
    /// frame creates them again.
    pub(crate) fn release_effect_textures(&mut self) {
        if !self.effects.pool.textures.is_empty() {
            self.effects.pool.textures.clear();
            if self.check_device().is_ok() {
                self.return_released_memory();
            }
        }
    }

    /// Has the driver give back the memory of released textures, which it
    /// otherwise keeps for new ones. New textures take longer after that, so
    /// this is for when none are expected.
    fn return_released_memory(&self) {
        let Some(devices) = &self.devices else {
            return;
        };
        // SAFETY: a context can be flushed and a device trimmed at any time.
        // Textures are only freed once the context has submitted its commands.
        unsafe {
            devices.device_context.Flush();
            match devices.device.cast::<IDXGIDevice3>() {
                Ok(device) => device.Trim(),
                Err(error) => log::warn!("the device can't be trimmed: {error}"),
            }
        }
    }

    /// Blurs `source` with standard deviation `sigma`, in its pixels. Wide
    /// blurs go down a chain of half-size tent downsamples and end with a
    /// Gaussian there; the composite magnifies the result through a cubic
    /// B-spline. The variance the downsamples and the magnification add comes
    /// off the Gaussian, so the whole is `sigma`. `consume` lets the source go
    /// back to the pool.
    fn blur(&mut self, source: Blurred, sigma: f32, consume: bool) -> Result<Blurred> {
        if sigma <= MIN_SIGMA {
            return Ok(source);
        }
        let variance = sigma * sigma;
        // In the current level's texels, what remains for its Gaussian.
        let remaining = |image: &Blurred, added: f32| {
            let scale = image.downscale;
            let magnified = if scale > 1.0 {
                BSPLINE_VARIANCE * scale * scale
            } else {
                0.0
            };
            ((variance - added - magnified) / (scale * scale))
                .max(0.0)
                .sqrt()
        };
        let mut current = source;
        let mut owned = consume;
        let mut added = 0.0;
        // A read region cut off by the window's edge may be a pixel wide and
        // still long, so each side shrinks until it can't.
        while remaining(&current, added) > MAX_PASS_SIGMA && current.size != [1, 1] {
            let size = [current.size[0].div_ceil(2), current.size[1].div_ceil(2)];
            let next = self.acquire(size, false)?;
            self.blur_pass(&current, next, size, BlurPass::Downsample)?;
            if owned {
                self.effects.pool.release(current.texture);
            }
            added += TENT_VARIANCE * current.downscale * current.downscale;
            current = Blurred {
                texture: next,
                size,
                downscale: current.downscale * 2.0,
            };
            owned = true;
        }
        let sigma = remaining(&current, added);
        // Blurring a single pixel changes nothing.
        if sigma <= MIN_SIGMA || current.size == [1, 1] {
            return Ok(current);
        }
        let horizontal = self.acquire(current.size, false)?;
        let pass = |axis| BlurPass::Gaussian { axis, sigma };
        self.blur_pass(&current, horizontal, current.size, pass([1.0, 0.0]))?;
        if owned {
            self.effects.pool.release(current.texture);
        }
        let horizontal = Blurred {
            texture: horizontal,
            ..current
        };
        let vertical = self.acquire(current.size, false)?;
        self.blur_pass(&horizontal, vertical, current.size, pass([0.0, 1.0]))?;
        self.effects.pool.release(horizontal.texture);
        Ok(Blurred {
            texture: vertical,
            ..current
        })
    }

    /// Draws `source` into the first `size` pixels of `destination`.
    fn blur_pass(
        &self,
        source: &Blurred,
        destination: usize,
        size: [u32; 2],
        pass: BlurPass,
    ) -> Result<()> {
        let pool = &self.effects.pool;
        let [source_width, source_height] = pool.size(source.texture);
        let texel = [1.0 / source_width as f32, 1.0 / source_height as f32];
        let mut params = BlurParams {
            source_max: [
                (source.size[0] as f32 - 0.5) * texel[0],
                (source.size[1] as f32 - 0.5) * texel[1],
            ],
            ..BlurParams::default()
        };
        match pass {
            BlurPass::Downsample => {
                params.source_scale = [2.0 * texel[0], 2.0 * texel[1]];
                params.step = texel;
                params.mode = BLUR_DOWNSAMPLE;
            }
            BlurPass::Gaussian { axis, sigma } => {
                params.source_scale = texel;
                params.step = [axis[0] * texel[0], axis[1] * texel[1]];
                params.mode = BLUR_GAUSSIAN;
                params.set_gaussian(sigma);
            }
        }
        let viewport = D3D11_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: size[0] as f32,
            Height: size[1] as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let view = pool.textures[destination]
            .render_target_view
            .as_ref()
            .context("layer texture without a view")?;
        self.draw_blur(&params, view, viewport, source.texture)
    }

    /// Runs the blur shader with `params` from the pooled texture `source`.
    fn draw_blur(
        &self,
        params: &BlurParams,
        destination: &ID3D11RenderTargetView,
        viewport: D3D11_VIEWPORT,
        source: usize,
    ) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let context = &devices.device_context;
        update_buffer(
            context,
            self.effects
                .blur_params
                .as_ref()
                .context("blur params missing")?,
            slice::from_ref(params),
        )?;
        unsafe {
            context.OMSetRenderTargets(Some(&[Some(destination.clone())]), None);
            context.RSSetViewports(Some(slice::from_ref(&viewport)));
            context.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            context.VSSetShader(&self.effects.blur_vertex, None);
            context.PSSetShader(&self.effects.blur_fragment, None);
            context.PSSetSamplers(0, Some(slice::from_ref(&self.globals.sampler)));
            context.PSSetShaderResources(4, Some(&[self.effects.pool.view(source)]));
            context.OMSetBlendState(&self.effects.replace_blend, None, 0xFFFFFFFF);
            context.Draw(3, 0);
            context.PSSetShaderResources(4, Some(&[None]));
        }
        Ok(())
    }

    fn acquire(&mut self, size: [u32; 2], depth: bool) -> Result<usize> {
        let devices = self.devices.as_ref().context("devices missing")?;
        self.effects
            .pool
            .acquire(&devices.device, &devices.device_context, size, depth)
    }
}

/// Render targets reused within and across frames.
#[derive(Default)]
struct TexturePool {
    textures: Vec<PooledTexture>,
    /// When the last frame began.
    frame_started: Option<Instant>,
}

struct PooledTexture {
    texture: ID3D11Texture2D,
    render_target_view: Option<ID3D11RenderTargetView>,
    shader_resource_view: Option<ID3D11ShaderResourceView>,
    depth_stencil_view: Option<ID3D11DepthStencilView>,
    size: [u32; 2],
    in_use: bool,
    /// Whether the last frame used it.
    in_last_frame: bool,
    /// When the last frame that used it began.
    last_used: Instant,
}

impl TexturePool {
    /// Makes every texture available, also those a failed frame left in use.
    fn begin_frame(&mut self, now: Instant) {
        self.trim(now);
        self.frame_started = Some(now);
        for texture in &mut self.textures {
            texture.in_use = false;
            texture.in_last_frame = false;
        }
    }

    /// Drops textures that weren't used lately, keeping those of the frame that
    /// is on screen, however old: the next frame likely needs them. Returns
    /// whether there were any.
    fn trim(&mut self, now: Instant) -> bool {
        let count = self.textures.len();
        self.textures.retain(|texture| {
            texture.in_last_frame
                || now.saturating_duration_since(texture.last_used) < POOL_IDLE_LIFETIME
        });
        self.textures.len() < count
    }

    /// A cleared texture of at least `size`, with a depth buffer if `depth`.
    fn acquire(
        &mut self,
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
        size: [u32; 2],
        depth: bool,
    ) -> Result<usize> {
        let now = self.frame_started.context("no frame has begun")?;
        let fits = |texture: &PooledTexture| {
            !texture.in_use
                && texture.size[0] >= size[0]
                && texture.size[1] >= size[1]
                && texture.depth_stencil_view.is_some() == depth
        };
        let area = |texture: &PooledTexture| texture.size[0] * texture.size[1];
        let index = match (0..self.textures.len())
            .filter(|&index| fits(&self.textures[index]))
            .min_by_key(|&index| area(&self.textures[index]))
        {
            Some(index) => index,
            None => {
                let size = size.map(|side| side.max(1).next_multiple_of(POOL_GRANULARITY));
                self.textures
                    .push(PooledTexture::new(device, size, depth, now)?);
                self.textures.len() - 1
            }
        };
        let texture = &mut self.textures[index];
        texture.in_use = true;
        texture.in_last_frame = true;
        texture.last_used = now;
        unsafe {
            if let Some(view) = &texture.render_target_view {
                context.ClearRenderTargetView(view, &[0.0; 4]);
            }
        }
        Ok(index)
    }

    fn release(&mut self, index: usize) {
        self.textures[index].in_use = false;
    }

    fn size(&self, index: usize) -> [u32; 2] {
        self.textures[index].size
    }

    fn view(&self, index: usize) -> Option<ID3D11ShaderResourceView> {
        self.textures[index].shader_resource_view.clone()
    }

    fn target(&self, index: usize, origin: [f32; 2], size: [u32; 2]) -> PassTarget {
        let texture = &self.textures[index];
        PassTarget {
            texture: texture.texture.clone(),
            render_target_view: texture.render_target_view.clone(),
            depth_stencil_view: texture.depth_stencil_view.clone(),
            origin,
            size,
        }
    }
}

impl PooledTexture {
    fn new(device: &ID3D11Device, size: [u32; 2], depth: bool, now: Instant) -> Result<Self> {
        let desc = D3D11_TEXTURE2D_DESC {
            Width: size[0],
            Height: size[1],
            MipLevels: 1,
            ArraySize: 1,
            Format: RENDER_TARGET_FORMAT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let mut texture = None;
        let mut render_target_view = None;
        let mut shader_resource_view = None;
        let mut depth_stencil_view = None;
        unsafe {
            device.CreateTexture2D(&desc, None, Some(&mut texture))?;
            let texture = texture.as_ref().context("creating a layer texture")?;
            device.CreateRenderTargetView(texture, None, Some(&mut render_target_view))?;
            device.CreateShaderResourceView(texture, None, Some(&mut shader_resource_view))?;
            if depth {
                let depth_desc = D3D11_TEXTURE2D_DESC {
                    Format: DXGI_FORMAT_D32_FLOAT,
                    BindFlags: D3D11_BIND_DEPTH_STENCIL.0 as u32,
                    ..desc
                };
                let mut depth_texture = None;
                device.CreateTexture2D(&depth_desc, None, Some(&mut depth_texture))?;
                let depth_texture = depth_texture.context("creating a layer depth buffer")?;
                device.CreateDepthStencilView(
                    &depth_texture,
                    None,
                    Some(&mut depth_stencil_view),
                )?;
            }
        }
        Ok(Self {
            texture: texture.context("creating a layer texture")?,
            render_target_view,
            shader_resource_view,
            depth_stencil_view,
            size,
            in_use: false,
            in_last_frame: false,
            last_used: now,
        })
    }
}

/// Mirrors `CompositeParams` in shaders.hlsl.
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct CompositeParams {
    rect: [f32; 4],
    matrix: [f32; 4],
    translation: [f32; 2],
    opacity: f32,
    mode: u32,
    content_mask: [f32; 4],
    texture_origin: [f32; 2],
    sharp_scale: [f32; 2],
    blur_scale: [f32; 4],
    glow_color: [f32; 4],
    glow_offset: [f32; 2],
    has_blur: u32,
    has_glow: u32,
    clip_bounds: [f32; 4],
    clip_radii: [f32; 4],
    has_clip: u32,
    mask_stop_count: u32,
    blend_mode: u32,
    saturation: f32,
    mask_line: [f32; 4],
    mask_offsets: [f32; 4],
    mask_alphas: [f32; 4],
    backdrop_origin: [f32; 2],
    backdrop_scale: [f32; 2],
    backdrop_max: [f32; 2],
    tone: [f32; 2],
    tint: [f32; 4],
    edge_scale: [f32; 2],
    edge_max: [f32; 2],
    refraction_thickness: f32,
    refraction_distance: f32,
    refraction_index: f32,
    dispersion: f32,
    fresnel_falloff: f32,
    fresnel_hardness: f32,
    fresnel_factor: f32,
    noise: f32,
    glare_angle: f32,
    glare_factor: f32,
    glare_falloff: f32,
    glare_hardness: f32,
    glare_convergence: f32,
    glare_opposite: f32,
    bleed_distance: f32,
    bleed_width: f32,
    bleed_strength: f32,
    smooth: u32,
    shape_count: u32,
    shape_smoothness: f32,
    shadow_offset: [f32; 2],
    shadow_expand: f32,
    shadow_opacity: f32,
    touch_position: [f32; 2],
    touch_radius: f32,
    touch_strength: f32,
    edge_reach: f32,
    pad: [f32; 3],
    shapes: [[f32; 4]; MAX_GLASS_SHAPES],
    shape_radii: [f32; MAX_GLASS_SHAPES],
}

impl CompositeParams {
    /// Parameters that draw the layer's texture over the target.
    fn new(layer: &EffectLayer, content: &EffectContent) -> Self {
        let effect = &content.effect;
        let [[xx, xy], [yx, yy]] = effect.transform.rotation_scale;
        let mut params = Self {
            rect: rect(content.texture_bounds),
            matrix: [xx, xy, yx, yy],
            translation: effect.transform.translation,
            opacity: effect.opacity,
            mode: COMPOSITE_OVER,
            content_mask: rect(layer.content_mask.bounds),
            texture_origin: [
                content.texture_bounds.origin.x.0,
                content.texture_bounds.origin.y.0,
            ],
            blend_mode: effect.blend as u32,
            ..Self::default()
        };
        if let Some(radii) = effect.clip {
            params.set_clip(effect.bounds, radii);
            params.rect = rect(content.texture_bounds.intersect(&effect.bounds));
        }
        if let Some(mask) = effect.mask {
            params.mask_line = [mask.start.x.0, mask.start.y.0, mask.end.x.0, mask.end.y.0];
            params.mask_stop_count = mask.stop_count;
            for (index, stop) in mask.stops.iter().enumerate() {
                params.mask_offsets[index] = stop.offset;
                params.mask_alphas[index] = stop.alpha;
            }
        }
        if let Some(glow) = effect.glow {
            let color = Rgba::from(glow.color);
            params.glow_color = [color.r, color.g, color.b, color.a];
            params.glow_offset = [glow.offset.x.0, glow.offset.y.0];
        }
        params
    }

    fn set_clip(&mut self, bounds: Bounds<ScaledPixels>, radii: gpui::Corners<ScaledPixels>) {
        self.has_clip = 1;
        self.clip_bounds = rect(bounds);
        self.clip_radii = [
            radii.top_left.0,
            radii.top_right.0,
            radii.bottom_right.0,
            radii.bottom_left.0,
        ];
    }

    fn set_sharp(&mut self, texture_size: [u32; 2]) {
        self.sharp_scale = [1.0 / texture_size[0] as f32, 1.0 / texture_size[1] as f32];
    }

    fn set_blurred(&mut self, image: &Blurred, texture_size: [u32; 2]) {
        self.has_blur = 1;
        self.blur_scale[0] = 1.0 / (texture_size[0] as f32 * image.downscale);
        self.blur_scale[1] = 1.0 / (texture_size[1] as f32 * image.downscale);
        self.set_smooth(image, SMOOTH_LAYER);
    }

    fn set_glow(&mut self, image: &Blurred, texture_size: [u32; 2]) {
        self.has_glow = 1;
        self.blur_scale[2] = 1.0 / (texture_size[0] as f32 * image.downscale);
        self.blur_scale[3] = 1.0 / (texture_size[1] as f32 * image.downscale);
        self.set_smooth(image, SMOOTH_GLOW);
    }

    fn set_backdrop(&mut self, backdrop: &Backdrop, texture_size: [u32; 2]) {
        let image = &backdrop.image;
        self.backdrop_origin = backdrop.origin;
        self.backdrop_scale = [
            1.0 / (texture_size[0] as f32 * image.downscale),
            1.0 / (texture_size[1] as f32 * image.downscale),
        ];
        self.backdrop_max = [
            (image.size[0] as f32 - 0.5) / texture_size[0] as f32,
            (image.size[1] as f32 - 0.5) / texture_size[1] as f32,
        ];
        self.set_smooth(image, SMOOTH_BACKDROP);
    }

    fn set_edge(&mut self, image: &Blurred, texture_size: [u32; 2]) {
        self.edge_scale = [
            1.0 / (texture_size[0] as f32 * image.downscale),
            1.0 / (texture_size[1] as f32 * image.downscale),
        ];
        self.edge_max = [
            (image.size[0] as f32 - 0.5) / texture_size[0] as f32,
            (image.size[1] as f32 - 0.5) / texture_size[1] as f32,
        ];
        self.set_smooth(image, SMOOTH_EDGE);
    }

    /// Images blurred at a lower resolution are magnified through a B-spline.
    fn set_smooth(&mut self, image: &Blurred, bit: u32) {
        if image.downscale > 1.0 {
            self.smooth |= bit;
        }
    }

    fn set_material(&mut self, backdrop: &PaintBackdrop) {
        self.saturation = backdrop.saturation;
        self.tone = [backdrop.black, backdrop.white];
        let tint = Rgba::from(backdrop.tint);
        self.tint = [tint.r, tint.g, tint.b, tint.a];
        // Where `(1 - x * falloff + hardness)^5` reaches zero.
        let light_reach = |falloff: f32, hardness: f32| (1.0 + hardness) / falloff.max(1e-6);
        let mut reach = 0.0_f32;
        if let Some(refraction) = backdrop.refraction {
            self.refraction_thickness = refraction.thickness.0;
            self.refraction_distance = refraction.distance.0;
            self.refraction_index = 1.0 / refraction.index.max(1.0);
            self.dispersion = refraction.dispersion;
            reach = reach.max(refraction.thickness.0);
        }
        if let Some(fresnel) = backdrop.fresnel {
            self.fresnel_falloff = fresnel.falloff;
            self.fresnel_hardness = fresnel.hardness;
            self.fresnel_factor = fresnel.factor;
            reach = reach.max(light_reach(fresnel.falloff, fresnel.hardness));
        }
        if let Some(glare) = backdrop.glare {
            self.glare_angle = glare.angle.0;
            self.glare_factor = glare.factor;
            self.glare_falloff = glare.falloff;
            self.glare_hardness = glare.hardness;
            self.glare_convergence = glare.convergence;
            self.glare_opposite = glare.opposite;
            reach = reach.max(light_reach(glare.falloff, glare.hardness));
        }
        if let Some(bleed) = backdrop.bleed {
            self.bleed_distance = bleed.distance.0;
            self.bleed_width = bleed.width.0;
            self.bleed_strength = bleed.strength;
            reach = reach.max(bleed.width.0);
        }
        self.edge_reach = reach;
        if let Some(shadow) = backdrop.shadow {
            self.shadow_offset = [shadow.offset.x.0, shadow.offset.y.0];
            self.shadow_expand = shadow.expand.0;
            self.shadow_opacity = shadow.opacity;
        }
        if let Some(touch) = backdrop.touch {
            self.touch_position = [touch.position.x.0, touch.position.y.0];
            self.touch_radius = touch.radius.0;
            self.touch_strength = touch.strength;
        }
        if let Some(shapes) = backdrop.shapes {
            self.shape_count = shapes.count as u32;
            self.shape_smoothness = shapes.smoothness.0;
            for index in 0..shapes.count {
                self.shapes[index] = rect(shapes.bounds[index]);
                self.shape_radii[index] = shapes.radii[index].0;
            }
        }
        self.noise = backdrop.noise;
    }
}

/// Mirrors `BlurParams` in shaders.hlsl.
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct BlurParams {
    source_scale: [f32; 2],
    step: [f32; 2],
    taps: [[f32; 4]; 4],
    center_weight: f32,
    tap_count: u32,
    source_max: [f32; 2],
    mode: u32,
    pad: [f32; 3],
}

impl BlurParams {
    /// Weights of a Gaussian with standard deviation `sigma`, at most
    /// [`MAX_PASS_SIGMA`], out to three deviations, with neighbouring taps
    /// folded into one bilinear sample.
    fn set_gaussian(&mut self, sigma: f32) {
        let radius = (sigma * 3.0).ceil() as usize;
        let weight = |offset: usize| (-((offset * offset) as f32) / (2.0 * sigma * sigma)).exp();
        let total = 1.0 + 2.0 * (1..=radius).map(weight).sum::<f32>();
        self.center_weight = 1.0 / total;
        for (pair, first) in (1..=radius).step_by(2).enumerate() {
            let (near, far) = (
                weight(first),
                if first < radius {
                    weight(first + 1)
                } else {
                    0.0
                },
            );
            let offset = (first as f32 * near + (first + 1) as f32 * far) / (near + far);
            let register = &mut self.taps[pair / 2];
            register[(pair % 2) * 2] = offset;
            register[(pair % 2) * 2 + 1] = (near + far) / total;
            self.tap_count = pair as u32 + 1;
        }
    }
}

/// Mirrors `ShaderParams` in [`SHADER_PRELUDE`].
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct ShaderParams {
    bounds: [f32; 4],
    content_mask: [f32; 4],
    corner_radii: [f32; 4],
    time: f32,
    opacity: f32,
    pad: [f32; 2],
    params: [[f32; 4]; gpui::SHADER_PARAMS],
}

fn rect(bounds: Bounds<ScaledPixels>) -> [f32; 4] {
    [
        bounds.origin.x.0,
        bounds.origin.y.0,
        bounds.size.width.0,
        bounds.size.height.0,
    ]
}

/// Draws premultiplied colors over the target, or replaces it.
fn premultiplied_blend_state(device: &ID3D11Device, blend: bool) -> Result<ID3D11BlendState> {
    let mut desc = D3D11_BLEND_DESC::default();
    let target = &mut desc.RenderTarget[0];
    target.BlendEnable = blend.into();
    target.BlendOp = D3D11_BLEND_OP_ADD;
    target.BlendOpAlpha = D3D11_BLEND_OP_ADD;
    target.SrcBlend = D3D11_BLEND_ONE;
    target.SrcBlendAlpha = D3D11_BLEND_ONE;
    target.DestBlend = if blend {
        D3D11_BLEND_INV_SRC_ALPHA
    } else {
        D3D11_BLEND_ZERO
    };
    target.DestBlendAlpha = target.DestBlend;
    target.RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8;
    let mut state = None;
    unsafe { device.CreateBlendState(&desc, Some(&mut state))? };
    state.context("creating a blend state")
}

/// Compiles `shader` unless that was done before. Any thread may call this;
/// renderers drawing the shader meanwhile wait for the result.
pub fn compile_shader(shader: &CustomShader) {
    LazyLock::force(&SHADER_VERTEX_BYTES);
    shader_fragment_bytes(shader);
}

/// The vertex stage of application shaders, or `None` if it doesn't compile.
static SHADER_VERTEX_BYTES: LazyLock<Option<Vec<u8>>> = LazyLock::new(|| {
    compile(
        &format!("{SHADER_PRELUDE}{SHADER_VERTEX}"),
        "shader_vertex",
        "vs_4_1",
    )
    .inspect_err(|error| log::error!("compiling the shader vertex stage: {error:#}"))
    .ok()
});

/// `None` for a source that doesn't compile; unset until it was tried.
type ShaderBytes = Arc<OnceLock<Option<Vec<u8>>>>;

/// The compiled `shader`. Compiled code doesn't depend on the device, so the
/// windows of the process share it and it survives the device.
fn shader_fragment_bytes(shader: &CustomShader) -> ShaderBytes {
    static BYTES: LazyLock<Mutex<HashMap<u64, ShaderBytes>>> = LazyLock::new(Default::default);
    let bytes = BYTES
        .lock()
        .expect("shader cache poisoned")
        .entry(shader.id())
        .or_default()
        .clone();
    bytes.get_or_init(|| {
        let started = Instant::now();
        let source = format!("{SHADER_PRELUDE}{}\n{SHADER_FRAGMENT}", shader.source());
        compile(&source, "shader_fragment", "ps_4_1")
            .inspect(|_| log::debug!("compiled an application shader in {:?}", started.elapsed()))
            .inspect_err(|error| log::error!("compiling an application shader: {error:#}"))
            .ok()
    });
    bytes
}

fn compile(source: &str, entry_point: &str, target: &str) -> Result<Vec<u8>> {
    let entry_point = format!("{entry_point}\0");
    let target = format!("{target}\0");
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    let result = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            PCSTR::null(),
            None,
            None,
            PCSTR(entry_point.as_ptr()),
            PCSTR(target.as_ptr()),
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    let blob_bytes = |blob: &ID3DBlob| unsafe {
        slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()).to_vec()
    };
    if let Err(error) = result {
        let message = errors
            .as_ref()
            .map(|errors| String::from_utf8_lossy(&blob_bytes(errors)).into_owned())
            .unwrap_or_default();
        anyhow::bail!("{error}: {message}");
    }
    Ok(blob_bytes(&code.context("D3DCompile returned no code")?))
}

/// Declarations an application shader is compiled with.
const SHADER_PRELUDE: &str = r#"
cbuffer GlobalParams: register(b0) {
    float4 gamma_ratios;
    float2 global_viewport_size;
    float grayscale_enhanced_contrast;
    float subpixel_enhanced_contrast;
    uint is_bgr;
    float depth_scale;
    float2 global_origin;
};

cbuffer ShaderParams: register(b4) {
    float4 shader_bounds;
    float4 shader_content_mask;
    float4 shader_corner_radii;
    float shader_time;
    float shader_opacity;
    float2 shader_pad;
    float4 params[16];
};

struct ShaderInput {
    // Device pixels from the quad's top left corner.
    float2 position;
    // The quad's size in device pixels.
    float2 size;
    // position / size.
    float2 uv;
    float time;
};

struct ShaderVertexOutput {
    float4 position: SV_Position;
    float2 local: TEXCOORD0;
    float4 clip_distance: SV_ClipDistance;
};
"#;

const SHADER_VERTEX: &str = r#"
ShaderVertexOutput shader_vertex(uint vertex_id: SV_VertexID) {
    float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
    float2 local = unit_vertex * shader_bounds.zw;
    float2 window = shader_bounds.xy + local;
    float2 device = (window - global_origin) / global_viewport_size * float2(2.0, -2.0) + float2(-1.0, 1.0);
    float2 mask_min = window - shader_content_mask.xy;
    float2 mask_max = shader_content_mask.xy + shader_content_mask.zw - window;
    ShaderVertexOutput output;
    output.position = float4(device, 0.0, 1.0);
    output.local = local;
    output.clip_distance = float4(mask_min.x, mask_max.x, mask_min.y, mask_max.y);
    return output;
}
"#;

const SHADER_FRAGMENT: &str = r#"
float shader_coverage(float2 local) {
    float2 half_size = shader_bounds.zw * 0.5;
    float2 center_to_point = local - half_size;
    float radius = center_to_point.x < 0.0
        ? (center_to_point.y < 0.0 ? shader_corner_radii.x : shader_corner_radii.w)
        : (center_to_point.y < 0.0 ? shader_corner_radii.y : shader_corner_radii.z);
    float2 corner_to_point = abs(center_to_point) - half_size + radius;
    float distance = length(max(corner_to_point, 0.0)) + min(max(corner_to_point.x, corner_to_point.y), 0.0) - radius;
    return saturate(0.5 - distance);
}

float4 shader_fragment(ShaderVertexOutput input): SV_Target {
    ShaderInput shader_input;
    shader_input.position = input.local;
    shader_input.size = shader_bounds.zw;
    shader_input.uv = input.local / shader_bounds.zw;
    shader_input.time = shader_time;
    float4 color = shade(shader_input);
    color.a *= shader_opacity * shader_coverage(input.local);
    return color;
}
"#;

#[cfg(test)]
mod tests;
