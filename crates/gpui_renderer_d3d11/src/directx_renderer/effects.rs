//! Effect layers.
//!
//! Before the window's pass, each effect layer's subtree is drawn into a pooled
//! texture of its own, inner layers first. That can't happen in the middle of another pass, which would have its
//! instance buffers overwritten. Passes then composite each layer at its place
//! in the drawing order.

use std::{
    slice,
    time::{Duration, Instant},
};

use anyhow::{Context as _, Result};
use gpui::{Bounds, EffectContent, EffectLayer, ScaledPixels, Scene, quad_depth_scale};
use windows::{
    Win32::Graphics::{
        Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
        Direct3D11::{
            D3D11_BIND_DEPTH_STENCIL, D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE,
            D3D11_BLEND_DESC, D3D11_BLEND_INV_SRC_ALPHA, D3D11_BLEND_ONE, D3D11_BLEND_OP_ADD,
            D3D11_CLEAR_DEPTH, D3D11_COLOR_WRITE_ENABLE_ALL, D3D11_DEPTH_WRITE_MASK_ZERO,
            D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, ID3D11BlendState, ID3D11Buffer,
            ID3D11DepthStencilState, ID3D11DepthStencilView, ID3D11Device, ID3D11DeviceContext,
            ID3D11PixelShader, ID3D11RenderTargetView, ID3D11ShaderResourceView,
            ID3D11VertexShader,
        },
        Dxgi::{
            Common::{DXGI_FORMAT_D32_FLOAT, DXGI_SAMPLE_DESC},
            IDXGIDevice3,
        },
    },
    core::Interface,
};

use super::{
    D3D11Renderer, PassTarget, RENDER_TARGET_FORMAT, create_constant_buffer,
    create_depth_stencil_state, create_fragment_shader, create_vertex_shader,
    shader_resources::{ShaderModule, ShaderStage, shader_bytes},
    update_buffer,
};

/// Pooled textures grow in steps of this many pixels, so that layers whose
/// size changes a little from frame to frame keep their texture.
const POOL_GRANULARITY: u32 = 64;
/// How long a pooled texture that frames stopped using is kept for the next
/// frame that needs one like it.
const POOL_IDLE_LIFETIME: Duration = Duration::from_secs(2);

pub(super) struct EffectRenderer {
    composite_vertex: ID3D11VertexShader,
    composite_fragment: ID3D11PixelShader,
    composite_params: Option<ID3D11Buffer>,
    premultiplied_blend: ID3D11BlendState,
    depth_test: ID3D11DepthStencilState,
    pool: TexturePool,
    /// The texture of each effect content of the frame, by pool index.
    layers: Vec<Option<usize>>,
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
            composite_params: create_constant_buffer::<CompositeParams>(device)?,
            premultiplied_blend: premultiplied_blend_state(device)?,
            depth_test: create_depth_stencil_state(device, D3D11_DEPTH_WRITE_MASK_ZERO)?,
            pool: TexturePool::default(),
            layers: Vec::new(),
        })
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
        let buffers = [self.effects.composite_params.clone()];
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
        let texture = self.acquire(size)?;
        let target =
            self.effects
                .pool
                .target(texture, [bounds.origin.x.0, bounds.origin.y.0], size);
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

        self.effects.layers[index] = Some(texture);
        Ok(())
    }

    /// Composites `layers` into the target of the pass.
    pub(super) fn draw_effects(&mut self, root: &Scene, layers: &[EffectLayer]) -> Result<()> {
        for layer in layers {
            let content = &root.effect_contents()[layer.content];

            if let Some(texture) = self.effects.layers[layer.content] {
                let pool = &self.effects.pool;
                let mut params = CompositeParams::new(layer, content);
                params.set_sharp(pool.size(texture));
                self.composite(&params, pool.view(texture))?;
            }
        }
        Ok(())
    }

    /// Draws with layer colors, which are premultiplied.
    fn composite(
        &self,
        params: &CompositeParams,
        texture: Option<ID3D11ShaderResourceView>,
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
            context.PSSetShaderResources(4, Some(&[texture]));
            context.OMSetBlendState(&self.effects.premultiplied_blend, None, 0xFFFFFFFF);
            context.OMSetDepthStencilState(&self.effects.depth_test, 0);
            context.Draw(4, 0);
            context.PSSetShaderResources(4, Some(&[None]));
        }
        Ok(())
    }

    /// Drops the effect textures that frames stopped using a while ago. Called
    /// also when nothing is drawn, which is when a page with effects was left.
    pub fn trim_effect_textures(&mut self) {
        if !self.effects.pool.trim(Instant::now()) {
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
    pub fn release_effect_textures(&mut self) {
        if !self.effects.pool.textures.is_empty() {
            self.effects.pool.textures.clear();
            self.return_released_memory();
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

    fn acquire(&mut self, size: [u32; 2]) -> Result<usize> {
        let devices = self.devices.as_ref().context("devices missing")?;
        self.effects
            .pool
            .acquire(&devices.device, &devices.device_context, size)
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

    /// A cleared texture of at least `size`, with a depth buffer.
    fn acquire(
        &mut self,
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
        size: [u32; 2],
    ) -> Result<usize> {
        let now = self.frame_started.context("no frame has begun")?;
        let fits = |texture: &PooledTexture| {
            !texture.in_use && texture.size[0] >= size[0] && texture.size[1] >= size[1]
        };
        let area = |texture: &PooledTexture| texture.size[0] * texture.size[1];
        let index = match (0..self.textures.len())
            .filter(|&index| fits(&self.textures[index]))
            .min_by_key(|&index| area(&self.textures[index]))
        {
            Some(index) => index,
            None => {
                let size = size.map(|side| side.max(1).next_multiple_of(POOL_GRANULARITY));
                self.textures.push(PooledTexture::new(device, size, now)?);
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

    fn size(&self, index: usize) -> [u32; 2] {
        self.textures[index].size
    }

    fn view(&self, index: usize) -> Option<ID3D11ShaderResourceView> {
        self.textures[index].shader_resource_view.clone()
    }

    fn target(&self, index: usize, origin: [f32; 2], size: [u32; 2]) -> PassTarget {
        let texture = &self.textures[index];
        PassTarget {
            render_target_view: texture.render_target_view.clone(),
            depth_stencil_view: texture.depth_stencil_view.clone(),
            origin,
            size,
        }
    }
}

impl PooledTexture {
    fn new(device: &ID3D11Device, size: [u32; 2], now: Instant) -> Result<Self> {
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
            let depth_desc = D3D11_TEXTURE2D_DESC {
                Format: DXGI_FORMAT_D32_FLOAT,
                BindFlags: D3D11_BIND_DEPTH_STENCIL.0 as u32,
                ..desc
            };
            let mut depth_texture = None;
            device.CreateTexture2D(&depth_desc, None, Some(&mut depth_texture))?;
            let depth_texture = depth_texture.context("creating a layer depth buffer")?;
            device.CreateDepthStencilView(&depth_texture, None, Some(&mut depth_stencil_view))?;
        }
        Ok(Self {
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
    has_clip: u32,
    content_mask: [f32; 4],
    texture_origin: [f32; 2],
    sharp_scale: [f32; 2],
    clip_bounds: [f32; 4],
    clip_radii: [f32; 4],
    mask_line: [f32; 4],
    mask_offsets: [f32; 4],
    mask_alphas: [f32; 4],
    mask_stop_count: u32,
    pad: [f32; 3],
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
            content_mask: rect(layer.content_mask.bounds),
            texture_origin: [
                content.texture_bounds.origin.x.0,
                content.texture_bounds.origin.y.0,
            ],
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
}

fn rect(bounds: Bounds<ScaledPixels>) -> [f32; 4] {
    [
        bounds.origin.x.0,
        bounds.origin.y.0,
        bounds.size.width.0,
        bounds.size.height.0,
    ]
}

/// Draws premultiplied colors over the target.
fn premultiplied_blend_state(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    let mut desc = D3D11_BLEND_DESC::default();
    let target = &mut desc.RenderTarget[0];
    target.BlendEnable = true.into();
    target.BlendOp = D3D11_BLEND_OP_ADD;
    target.BlendOpAlpha = D3D11_BLEND_OP_ADD;
    target.SrcBlend = D3D11_BLEND_ONE;
    target.SrcBlendAlpha = D3D11_BLEND_ONE;
    target.DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
    target.DestBlendAlpha = target.DestBlend;
    target.RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8;
    let mut state = None;
    unsafe { device.CreateBlendState(&desc, Some(&mut state))? };
    state.context("creating a blend state")
}

#[cfg(test)]
mod tests;
