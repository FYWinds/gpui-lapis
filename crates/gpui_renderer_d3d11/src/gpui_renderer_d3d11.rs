#![cfg(target_os = "windows")]

mod directx_atlas;
mod directx_devices;
mod directx_renderer;
mod gpu_timer;
#[cfg(any(test, feature = "headless-renderer"))]
mod headless;
mod recovery;
mod session;
#[cfg(feature = "device-loss-simulation")]
mod simulation;
mod window_renderer;

pub use directx_renderer::compile_shader;
#[cfg(any(test, feature = "headless-renderer"))]
pub use headless::D3D11HeadlessRenderer;
pub use session::{D3D11Session, DeviceEvent};
#[cfg(feature = "device-loss-simulation")]
pub use simulation::{SimulatedDeviceLoss, simulate_device_loss};
pub use window_renderer::{D3D11WindowRenderer, FrameReadiness};

/// Text rendering preferences used by the D3D11 glyph shaders.
#[derive(Clone, Copy)]
pub struct FontRenderingParams {
    pub gamma_ratios: [f32; 4],
    pub grayscale_enhanced_contrast: f32,
    pub subpixel_enhanced_contrast: f32,
    pub is_bgr: bool,
}
