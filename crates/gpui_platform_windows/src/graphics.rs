use std::{sync::Arc, time::Duration};

use anyhow::Result;
use gpui::{
    CustomShader, DevicePixels, DrawnFrame, FrameId, GpuSpecs, PlatformAtlas, ProbeId, Scene, Size,
    WindowBackgroundAppearance,
};
#[cfg(feature = "d3d11")]
pub(crate) use gpui_renderer_d3d11::{DeviceEvent, FrameReadiness};
use windows::Win32::Foundation::HWND;

pub(crate) const WINDOWING_REQUIRES_D3D11: &str = "Windows windowing requires the `d3d11` feature";

#[cfg(feature = "d3d11")]
pub(crate) use gpui_renderer_d3d11::D3D11Session as GraphicsSession;

#[cfg(not(feature = "d3d11"))]
#[derive(Clone)]
pub(crate) enum GraphicsSession {}

#[cfg(not(feature = "d3d11"))]
#[allow(dead_code, reason = "without a renderer there is no device")]
pub(crate) enum DeviceEvent {
    Changed,
    Repaint,
}

#[cfg(not(feature = "d3d11"))]
#[allow(dead_code, reason = "without a renderer no window draws")]
pub(crate) enum FrameReadiness {
    Ready,
    Recreated,
    Unavailable,
}

/// Fails only if the app was built without a renderer. A device that can't be
/// created now is created later.
pub(crate) fn start_session(_disable_direct_composition: bool) -> Result<GraphicsSession> {
    cfg_select! {
        feature = "d3d11" => Ok(GraphicsSession::new(_disable_direct_composition)),
        _ => anyhow::bail!(WINDOWING_REQUIRES_D3D11),
    }
}

#[cfg(not(feature = "d3d11"))]
impl GraphicsSession {
    pub(crate) fn device_monitor(&self, _report: impl Fn(DeviceEvent) + Send + 'static) -> fn() {
        match *self {}
    }

    fn uses_direct_composition(&self) -> bool {
        match *self {}
    }
}

/// Hidden Win32 tests use the real window procedure without creating a swap chain.
#[derive(Clone)]
pub(crate) enum WindowGraphics {
    D3D11(GraphicsSession),
    #[cfg(test)]
    Unrendered,
}

impl WindowGraphics {
    pub(crate) fn uses_direct_composition(&self) -> bool {
        match *self {
            Self::D3D11(ref session) => session.uses_direct_composition(),
            #[cfg(test)]
            Self::Unrendered => false,
        }
    }

    pub(crate) fn create_renderer(&self, _hwnd: HWND) -> GraphicsRenderer {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref session) => {
                let params = crate::direct_write::system_font_rendering_params();
                GraphicsRenderer::D3D11(session.create_renderer(_hwnd, params.into()))
            }
            #[cfg(not(feature = "d3d11"))]
            Self::D3D11(ref session) => match *session {},
            #[cfg(test)]
            Self::Unrendered => GraphicsRenderer::Unrendered,
        }
    }
}

pub(crate) enum GraphicsRenderer {
    #[cfg(feature = "d3d11")]
    D3D11(gpui_renderer_d3d11::D3D11WindowRenderer),
    #[cfg(test)]
    Unrendered,
}

impl GraphicsRenderer {
    /// Lets go of a device that was lost or replaced.
    pub(crate) fn follow_devices(&mut self, _visible: bool) {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref mut renderer) => renderer.follow_devices(_visible),
            #[cfg(test)]
            Self::Unrendered => {}
        }
    }

    /// Has to be called before a frame is painted.
    pub(crate) fn prepare_frame(&mut self) -> FrameReadiness {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref mut renderer) => renderer.prepare_frame(),
            #[cfg(test)]
            Self::Unrendered => FrameReadiness::Ready,
        }
    }

    pub(crate) fn resize(&mut self, _size: Size<DevicePixels>) {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref mut renderer) => renderer.resize(_size),
            #[cfg(test)]
            Self::Unrendered => {}
        }
    }

    pub(crate) fn draw(
        &mut self,
        _scene: &Scene,
        _background: WindowBackgroundAppearance,
    ) -> Result<()> {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref mut renderer) => renderer.draw(_scene, _background),
            #[cfg(test)]
            Self::Unrendered => Ok(()),
        }
    }

    /// The frame that the last call of [`Self::draw`] presented, if it did.
    pub(crate) fn drawn_frame(&self) -> Option<DrawnFrame> {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref renderer) => renderer.drawn_frame(),
            #[cfg(test)]
            Self::Unrendered => None,
        }
    }

    pub(crate) fn measure_gpu_time(&mut self, _enabled: bool) {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref mut renderer) => renderer.measure_gpu_time(_enabled),
            #[cfg(test)]
            Self::Unrendered => {}
        }
    }

    pub(crate) fn take_gpu_times(&mut self) -> Vec<(FrameId, Duration)> {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref mut renderer) => renderer.take_gpu_times(),
            #[cfg(test)]
            Self::Unrendered => Vec::new(),
        }
    }

    pub(crate) fn take_backdrop_readings(&mut self) -> Vec<(ProbeId, f32)> {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref mut renderer) => renderer.take_backdrop_readings(),
            #[cfg(test)]
            Self::Unrendered => Vec::new(),
        }
    }

    pub(crate) fn shader_compiler(&self) -> Option<fn(&CustomShader)> {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(_) => Some(gpui_renderer_d3d11::compile_shader),
            #[cfg(test)]
            Self::Unrendered => None,
        }
    }

    /// Drops effect textures that are no longer used.
    pub(crate) fn trim_effect_textures(&mut self) {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref mut renderer) => renderer.trim_effect_textures(),
            #[cfg(test)]
            Self::Unrendered => {}
        }
    }

    /// Drops all effect textures while the window can't be seen.
    pub(crate) fn release_effect_textures(&mut self) {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref mut renderer) => renderer.release_effect_textures(),
            #[cfg(test)]
            Self::Unrendered => {}
        }
    }

    #[cfg(feature = "test-support")]
    pub(crate) fn render_to_image(
        &mut self,
        _scene: &Scene,
        _background: WindowBackgroundAppearance,
    ) -> Result<gpui::BgraImage> {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref mut renderer) => renderer.render_to_image(_scene, _background),
            #[cfg(test)]
            Self::Unrendered => anyhow::bail!("Cannot capture an unrendered test window"),
        }
    }

    pub(crate) fn sprite_atlas(&self) -> Arc<dyn PlatformAtlas> {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref renderer) => renderer.sprite_atlas(),
            #[cfg(test)]
            Self::Unrendered => Arc::new(gpui::HeadlessAtlas::default()),
        }
    }

    pub(crate) fn gpu_specs(&self) -> Option<GpuSpecs> {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref renderer) => gpui_util::ResultExt::log_err(renderer.gpu_specs()?),
            #[cfg(test)]
            Self::Unrendered => None,
        }
    }
}
