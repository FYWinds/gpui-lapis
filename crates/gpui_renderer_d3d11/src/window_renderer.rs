use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::Result;
use gpui::{
    DevicePixels, DrawnFrame, FrameId, GpuSpecs, PlatformAtlas, ProbeId, Scene, Size,
    WindowBackgroundAppearance,
};
use windows::Win32::Foundation::HWND;

use crate::FontRenderingParams;
use crate::directx_atlas::DirectXAtlas;
use crate::directx_devices::DirectXDevices;
use crate::directx_renderer::{D3D11Renderer, DirectComposition, RenderTargetKind};
use crate::session::SharedDevices;

/// Before a window tries again after its resources couldn't be created;
/// doubled each time.
const RETRY_PAUSE: Duration = Duration::from_millis(100);
const MAX_RETRY_PAUSE: Duration = Duration::from_secs(10);
/// After how many failures in a row the devices are taken to be at fault.
const MAX_FAILURES: u32 = 5;

/// Whether a window can draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameReadiness {
    Ready,
    /// There is a new renderer, which has nothing yet of what earlier frames
    /// uploaded: everything has to be painted again.
    Recreated,
    /// The graphics device is lost.
    Unavailable,
}

/// Draws a window, for as long as it is open. Follows the session through
/// lost and replaced devices.
pub struct D3D11WindowRenderer {
    target: RenderTargetKind,
    font_params: FontRenderingParams,
    devices: Arc<SharedDevices>,
    /// The generation of devices that `renderer` uses or failed with.
    generation: u64,
    atlas: Arc<DirectXAtlas>,
    /// `None` while there is no device, or none that works for this window.
    renderer: Option<D3D11Renderer>,
    /// What the window showed when its renderer was dropped, to stay there
    /// until the next one has drawn.
    shown: Option<DirectComposition>,
    size: Size<DevicePixels>,
    /// Failures in a row to create or resize the renderer.
    failures: u32,
    retry_at: Option<Instant>,
    /// Number of frames drawn, used as the next `FrameId`.
    frames: u64,
    drawn: Option<DrawnFrame>,
    measures_gpu_time: bool,
}

impl D3D11WindowRenderer {
    pub(crate) fn new(
        hwnd: HWND,
        devices: Arc<SharedDevices>,
        disable_direct_composition: bool,
        font_params: FontRenderingParams,
    ) -> Self {
        if disable_direct_composition {
            log::info!("Direct Composition is disabled.");
        }
        let mut this = Self {
            target: RenderTargetKind::Window {
                hwnd,
                disable_direct_composition,
            },
            font_params,
            generation: devices.generation(),
            devices,
            atlas: Arc::new(DirectXAtlas::default()),
            renderer: None,
            shown: None,
            size: Size {
                width: DevicePixels(1),
                height: DevicePixels(1),
            },
            failures: 0,
            retry_at: None,
            frames: 0,
            drawn: None,
            measures_gpu_time: false,
        };
        this.prepare_frame();
        this
    }

    /// Lets go of devices that were replaced or lost. A window that is not
    /// `visible` doesn't keep what it showed, which holds on to the old device.
    pub fn follow_devices(&mut self, visible: bool) {
        let generation = self.devices.generation();
        if self.generation != generation {
            self.generation = generation;
            self.failures = 0;
            self.retry_at = None;
            self.release();
        }
        if !visible {
            self.shown = None;
        }
    }

    /// Creates the renderer again if its device was lost. Has to be called
    /// before each frame is painted, since painting fills the atlas.
    pub fn prepare_frame(&mut self) -> FrameReadiness {
        self.follow_devices(true);
        if let Some(renderer) = &self.renderer {
            if renderer.check_device().is_ok() {
                return FrameReadiness::Ready;
            }
            // The monitor finds out why.
            self.release();
            return FrameReadiness::Unavailable;
        }
        if self.retry_at.is_some_and(|at| Instant::now() < at) {
            return FrameReadiness::Unavailable;
        }
        let Some(devices) = self.devices.current().devices else {
            return FrameReadiness::Unavailable;
        };
        if devices.check().is_err() {
            return FrameReadiness::Unavailable;
        }
        match self.create_renderer(&devices) {
            Ok(renderer) => {
                self.renderer = Some(renderer);
                FrameReadiness::Recreated
            }
            Err(error) => {
                self.fail(&error);
                FrameReadiness::Unavailable
            }
        }
    }

    fn create_renderer(&mut self, devices: &DirectXDevices) -> Result<D3D11Renderer> {
        let mut renderer =
            D3D11Renderer::new(self.target, devices, self.font_params, self.atlas.clone())?;
        renderer.try_resize(self.size)?;
        renderer.measure_gpu_time(self.measures_gpu_time);
        renderer.replace_when_presented(self.shown.take());
        Ok(renderer)
    }

    /// Drops everything that belongs to the device.
    fn release(&mut self) {
        if let Some(mut renderer) = self.renderer.take() {
            self.shown = renderer.release();
        }
        self.atlas.release_device();
    }

    /// Gives the renderer up after `error`, and tries again later.
    fn fail(&mut self, error: &anyhow::Error) {
        self.release();
        self.failures += 1;
        let pause = RETRY_PAUSE
            .saturating_mul(1 << (self.failures - 1).min(16))
            .min(MAX_RETRY_PAUSE);
        self.retry_at = Some(Instant::now() + pause);
        log::error!(
            "Can't draw a window, failure {}, the next attempt is in {:.1} s: {error:#}",
            self.failures,
            pause.as_secs_f32(),
        );
        if self.failures == MAX_FAILURES {
            self.devices.reject(self.generation);
        }
    }

    /// Renders and presents a scene, or does nothing while there is no device.
    pub fn draw(
        &mut self,
        scene: &Scene,
        background_appearance: WindowBackgroundAppearance,
    ) -> Result<()> {
        self.drawn = None;
        let Some(renderer) = &mut self.renderer else {
            return Ok(());
        };
        self.frames += 1;
        let frame = FrameId(self.frames);
        let rendered = renderer.render_window(scene, background_appearance, frame);
        let is_rendered = rendered.is_ok();
        match rendered.and_then(|()| renderer.present()) {
            Ok(()) => {
                self.failures = 0;
                self.drawn = Some(DrawnFrame {
                    id: Some(frame),
                    redrawn: 1.0,
                });
            }
            Err(error) if renderer.check_device().is_err() => {
                log::warn!("A frame was lost with the graphics device: {error:#}");
                self.release();
            }
            Err(error) if is_rendered => self.fail(&error),
            // The scene is at fault.
            Err(error) => return Err(error),
        }
        Ok(())
    }

    /// The frame that the last call of [`Self::draw`] presented, if it did.
    pub fn drawn_frame(&self) -> Option<DrawnFrame> {
        self.drawn
    }

    /// Starts or stops measuring the GPU time of frames.
    pub fn measure_gpu_time(&mut self, enabled: bool) {
        self.measures_gpu_time = enabled;
        if let Some(renderer) = &mut self.renderer {
            renderer.measure_gpu_time(enabled);
        }
    }

    /// Takes the GPU times that arrived since the last call.
    pub fn take_gpu_times(&mut self) -> Vec<(FrameId, Duration)> {
        self.renderer
            .as_mut()
            .map(D3D11Renderer::take_gpu_times)
            .unwrap_or_default()
    }

    /// Resizes the render target.
    pub fn resize(&mut self, new_size: Size<DevicePixels>) {
        self.size = new_size;
        let Some(renderer) = &mut self.renderer else {
            return;
        };
        if let Err(error) = renderer.try_resize(new_size) {
            if renderer.check_device().is_err() {
                self.release();
            } else {
                self.fail(&error);
            }
        }
    }

    /// Returns the atlas used to store sprites for this window. It stays the
    /// same when the device is replaced.
    pub fn sprite_atlas(&self) -> Arc<dyn PlatformAtlas> {
        self.atlas.clone()
    }

    /// Returns the specifications of the GPU used, or `None` while there is no
    /// device to draw with.
    pub fn gpu_specs(&self) -> Option<Result<GpuSpecs>> {
        let devices = self.devices.current().devices?;
        devices.check().is_ok().then(|| devices.specs())
    }

    /// Takes the measurements of backdrop probes that arrived since the last call.
    pub fn take_backdrop_readings(&mut self) -> Vec<(ProbeId, f32)> {
        self.renderer
            .as_mut()
            .map(D3D11Renderer::take_backdrop_readings)
            .unwrap_or_default()
    }

    /// Drops the effect textures that frames stopped using a while ago.
    pub fn trim_effect_textures(&mut self) {
        if let Some(renderer) = &mut self.renderer {
            renderer.trim_effect_textures();
        }
    }

    /// Drops all effect textures, for a window that can't be seen.
    pub fn release_effect_textures(&mut self) {
        if let Some(renderer) = &mut self.renderer {
            renderer.release_effect_textures();
        }
    }

    /// Renders `scene` without presenting it and returns the picture.
    #[cfg(feature = "test-support")]
    pub fn render_to_image(
        &mut self,
        scene: &Scene,
        background_appearance: WindowBackgroundAppearance,
    ) -> Result<gpui::BgraImage> {
        use anyhow::Context as _;

        self.renderer
            .as_mut()
            .context("nothing was drawn since the graphics device was lost")?
            .render_to_image(scene, background_appearance)
    }
}
