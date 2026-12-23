use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use windows::Win32::{
    Foundation::HWND,
    Graphics::Dxgi::{
        DXGI_ERROR_DEVICE_HUNG, DXGI_ERROR_DEVICE_REMOVED, DXGI_ERROR_DEVICE_RESET,
        DXGI_ERROR_DRIVER_INTERNAL_ERROR, DXGI_ERROR_INVALID_CALL,
    },
};

use crate::FontRenderingParams;
use crate::directx_devices::{AdapterIdentity, DirectXDevices, preferred_adapter};
use crate::recovery::{AdapterScope, RecoverySchedule};
use crate::window_renderer::D3D11WindowRenderer;

/// When windows present again after a recovery. The compositor gets over a
/// driver reset in its own time and can lose what was presented before.
const REPAINT_AFTER: [Duration; 2] = [Duration::from_millis(500), Duration::from_secs(2)];

/// The D3D11 devices shared by the windows of a platform instance.
///
/// Devices can be lost at any time. [`D3D11Session::device_monitor`] replaces
/// them, and each window's renderer follows before it draws.
#[derive(Clone)]
pub struct D3D11Session {
    shared: Arc<SharedDevices>,
    disable_direct_composition: bool,
}

pub(crate) struct SharedDevices {
    current: Mutex<CurrentDevices>,
    /// The generation of devices that a window can't work with, although they
    /// don't report to be lost.
    rejected: AtomicU64,
    preferred: Option<AdapterIdentity>,
}

/// The devices to draw with, or none while they are lost.
#[derive(Clone)]
pub(crate) struct CurrentDevices {
    /// Changes whenever the devices do.
    pub(crate) generation: u64,
    pub(crate) devices: Option<DirectXDevices>,
}

impl SharedDevices {
    fn new(devices: Option<DirectXDevices>, preferred: Option<AdapterIdentity>) -> Self {
        Self {
            current: Mutex::new(CurrentDevices {
                generation: 1,
                devices,
            }),
            rejected: AtomicU64::new(0),
            preferred,
        }
    }

    pub(crate) fn generation(&self) -> u64 {
        self.current.lock().generation
    }

    pub(crate) fn current(&self) -> CurrentDevices {
        self.current.lock().clone()
    }

    /// Has the devices of `generation` replaced.
    pub(crate) fn reject(&self, generation: u64) {
        self.rejected.store(generation, Ordering::Release);
    }

    fn replace(&self, devices: Option<DirectXDevices>) -> u64 {
        let mut current = self.current.lock();
        current.generation += 1;
        current.devices = devices;
        current.generation
    }
}

impl D3D11Session {
    /// Creates the devices. If that fails, windows stay empty until the
    /// monitor has managed to.
    pub fn new(disable_direct_composition: bool) -> Self {
        let preferred = preferred_adapter()
            .inspect_err(|error| log::error!("Can't look for GPUs: {error:#}"))
            .unwrap_or_default();
        let devices = DirectXDevices::create(AdapterScope::Any, preferred)
            .inspect_err(|error| {
                log::error!("Can't create a graphics device yet, will keep trying: {error:#}");
            })
            .ok();
        Self {
            shared: Arc::new(SharedDevices::new(devices, preferred)),
            disable_direct_composition,
        }
    }

    /// Whether windows need a DirectComposition presentation target.
    pub fn uses_direct_composition(&self) -> bool {
        !self.disable_direct_composition
    }

    /// Creates the renderer for a window with the platform's font preferences.
    pub fn create_renderer(
        &self,
        hwnd: HWND,
        font_params: FontRenderingParams,
    ) -> D3D11WindowRenderer {
        D3D11WindowRenderer::new(
            hwnd,
            self.shared.clone(),
            self.disable_direct_composition,
            font_params,
        )
    }

    /// Returns a check for the frame thread, which replaces lost devices. It
    /// reports what windows have to do about it.
    pub fn device_monitor(
        &self,
        report: impl Fn(DeviceEvent) + Send + 'static,
    ) -> impl FnMut() + Send + 'static {
        let mut monitor = DeviceMonitor::new(self.shared.clone());
        move || {
            if let Some(event) = monitor.poll(Instant::now()) {
                report(event);
            }
        }
    }
}

/// What happened to the devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceEvent {
    /// They are gone, or there are new ones.
    Changed,
    /// Every window should present once more.
    Repaint,
}

pub(crate) struct DeviceMonitor {
    shared: Arc<SharedDevices>,
    /// What `shared` holds, which only the monitor changes.
    current: CurrentDevices,
    preferred: Option<AdapterIdentity>,
    schedule: RecoverySchedule,
    created: Instant,
    repaints: VecDeque<Instant>,
}

impl DeviceMonitor {
    pub(crate) fn new(shared: Arc<SharedDevices>) -> Self {
        let now = Instant::now();
        let current = shared.current();
        let preferred = shared.preferred;
        let mut schedule = RecoverySchedule::new(now);
        match &current.devices {
            Some(devices) => schedule.look_for_better(now, devices.rank(preferred)),
            None => schedule.lost(now),
        }
        Self {
            shared,
            current,
            preferred,
            schedule,
            created: now,
            repaints: VecDeque::new(),
        }
    }

    pub(crate) fn poll(&mut self, now: Instant) -> Option<DeviceEvent> {
        if self.current.devices.is_none() {
            return self.try_again(now);
        }
        if let Some(reason) = self.loss(now) {
            log::error!(
                "Lost the graphics device after {:.1} s: {reason}",
                now.duration_since(self.created).as_secs_f32(),
            );
            self.schedule.lost(now);
            if self.schedule.strikes() > 1 {
                log::warn!(
                    "That was loss {} in a row soon after a recovery{}",
                    self.schedule.strikes(),
                    if self.schedule.avoids_hardware() {
                        ", the CPU renders for a while"
                    } else {
                        ""
                    },
                );
            }
            self.replace(None);
            return Some(DeviceEvent::Changed);
        }
        if self.schedule.is_return_due(now) {
            return self.try_better(now);
        }
        self.repaints.pop_front_if(|at| *at <= now)?;
        Some(DeviceEvent::Repaint)
    }

    /// Why the devices can't be used any more, if they can't.
    fn loss(&mut self, now: Instant) -> Option<String> {
        #[cfg(feature = "device-loss-simulation")]
        if let Some(loss) = crate::simulation::take_loss() {
            if loss.forget_history {
                self.schedule.forget(now);
            }
            match self.current.devices.as_ref()?.removable.as_ref() {
                // SAFETY: removing a device only makes its calls fail.
                Some(device) => unsafe { device.RemoveDevice() },
                None => return Some(format!("{loss:?}")),
            }
        }
        // Otherwise only read by the simulation.
        let _ = now;

        let devices = self.current.devices.as_ref()?;
        if let Err(error) = devices.check() {
            let reason = match error.code() {
                DXGI_ERROR_DEVICE_HUNG => "DEVICE_HUNG",
                DXGI_ERROR_DEVICE_REMOVED => "DEVICE_REMOVED",
                DXGI_ERROR_DEVICE_RESET => "DEVICE_RESET",
                DXGI_ERROR_DRIVER_INTERNAL_ERROR => "DRIVER_INTERNAL_ERROR",
                DXGI_ERROR_INVALID_CALL => "INVALID_CALL",
                _ => "unknown reason",
            };
            return Some(format!("{reason} on {}, {error}", devices.name()));
        }
        (self.shared.rejected.load(Ordering::Acquire) == self.current.generation)
            .then(|| format!("a window can't draw with {}", devices.name()))
    }

    fn try_again(&mut self, now: Instant) -> Option<DeviceEvent> {
        let scope = self.schedule.due_attempt(now)?;
        // Without a GPU there is none to wait for.
        let scope = self.preferred.map_or(AdapterScope::Any, |_| scope);
        // An attempt can take a while itself.
        let attempt = Instant::now();
        let created = DirectXDevices::create(scope, self.preferred);
        let now = now + attempt.elapsed();
        match created {
            Ok(devices) => {
                let recovered = self.schedule.recovered(now, devices.rank(self.preferred));
                if let Some(recovered) = recovered {
                    log::info!(
                        "Recovered the graphics device after {:.1} s, at attempt {}",
                        recovered.after.as_secs_f32(),
                        recovered.attempts,
                    );
                }
                self.install(devices, now);
                Some(DeviceEvent::Changed)
            }
            Err(error) => {
                let (attempts, pause) = self.schedule.failed(now);
                log::warn!(
                    "Attempt {attempts} to recover the graphics device failed, \
                     the next is in {:.1} s: {error:#}",
                    pause.as_secs_f32(),
                );
                None
            }
        }
    }

    /// Moves to a better adapter than the one fallen back to, if one works.
    fn try_better(&mut self, now: Instant) -> Option<DeviceEvent> {
        let rank = self.current.devices.as_ref()?.rank(self.preferred);
        match DirectXDevices::create(AdapterScope::Above(rank), self.preferred) {
            Ok(devices) => {
                self.schedule.returned(now, devices.rank(self.preferred));
                log::info!("Returning to {}", devices.name());
                self.install(devices, now);
                Some(DeviceEvent::Changed)
            }
            Err(error) => {
                log::debug!("There is no better graphics adapter yet: {error:#}");
                self.schedule.look_for_better(now, rank);
                None
            }
        }
    }

    fn install(&mut self, devices: DirectXDevices, now: Instant) {
        // There may have been no GPU to prefer when the app started.
        if self.preferred.is_none() && !devices.is_software {
            self.preferred = Some(devices.identity);
        }
        self.created = now;
        self.repaints = REPAINT_AFTER.iter().map(|after| now + *after).collect();
        self.replace(Some(devices));
    }

    fn replace(&mut self, devices: Option<DirectXDevices>) {
        let generation = self.shared.replace(devices.clone());
        self.current = CurrentDevices {
            generation,
            devices,
        };
    }
}

// The device is removed through Direct3D 12, so every call after that fails as
// it does when a driver is reset.
#[cfg(all(test, feature = "device-loss-simulation", feature = "test-support"))]
mod tests {
    use std::borrow::Cow;

    use anyhow::{Context as _, Result};
    use gpui::{
        AtlasKey, BgraImage, Bounds, ContentMask, Corners, DevicePixels, ImageId, PlatformAtlas,
        PolychromeSprite, Quad, RenderImageParams, ScaledPixels, Scene, WindowBackgroundAppearance,
        point, size,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DestroyWindow, WS_EX_NOREDIRECTIONBITMAP, WS_POPUP,
    };
    use windows::core::w;

    use super::*;
    use crate::{FontRenderingParams, FrameReadiness};

    const SIDE: i32 = 64;
    const BACKGROUND: WindowBackgroundAppearance = WindowBackgroundAppearance::Transparent;

    /// A window that is never shown.
    struct HiddenWindow(HWND);

    impl HiddenWindow {
        fn new() -> Result<Self> {
            // SAFETY: the class belongs to the system and no pointers are kept.
            let window = unsafe {
                CreateWindowExW(
                    WS_EX_NOREDIRECTIONBITMAP,
                    w!("STATIC"),
                    None,
                    WS_POPUP,
                    0,
                    0,
                    SIDE,
                    SIDE,
                    None,
                    None,
                    None,
                    None,
                )
            }?;
            Ok(Self(window))
        }
    }

    impl Drop for HiddenWindow {
        fn drop(&mut self) {
            // SAFETY: the window was created on this thread and nobody else destroys it.
            unsafe { DestroyWindow(self.0) }.expect("the window is still there");
        }
    }

    fn renderer(window: &HiddenWindow, shared: &Arc<SharedDevices>) -> D3D11WindowRenderer {
        let font_params = FontRenderingParams {
            gamma_ratios: gpui::get_gamma_correction_ratios(1.8),
            grayscale_enhanced_contrast: 1.0,
            subpixel_enhanced_contrast: 0.5,
            is_bgr: false,
        };
        D3D11WindowRenderer::new(window.0, shared.clone(), false, font_params)
    }

    /// A rectangle with an image on it, which is put into the atlas.
    fn paint(atlas: &dyn PlatformAtlas) -> Result<Option<Scene>> {
        let key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(1),
            frame_index: 0,
        });
        let image = size(DevicePixels(8), DevicePixels(8));
        let tile = atlas.get_or_insert_with(key, &mut || {
            Ok(Some((image, Cow::Owned([200, 100, 50, 255].repeat(64)))))
        })?;
        let Some(tile) = tile else {
            return Ok(None);
        };
        let area = |origin: f32, side: f32| {
            Bounds::new(
                point(ScaledPixels(origin), ScaledPixels(origin)),
                size(ScaledPixels(side), ScaledPixels(side)),
            )
        };
        let content_mask = ContentMask {
            bounds: area(0., SIDE as f32),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(Quad {
            bounds: area(8., 40.),
            content_mask,
            background: gpui::blue().into(),
            ..Quad::default()
        });
        scene.insert_primitive(PolychromeSprite {
            order: 0,
            pad: 0,
            grayscale: false.into(),
            opacity: 1.,
            bounds: area(16., 24.),
            content_mask,
            corner_radii: Corners::default(),
            tile,
        });
        scene.finish();
        Ok(Some(scene))
    }

    fn picture(renderer: &mut D3D11WindowRenderer) -> Result<BgraImage> {
        let atlas = renderer.sprite_atlas();
        let scene = paint(atlas.as_ref())?.context("the atlas takes tiles")?;
        renderer.draw(&scene, BACKGROUND)?;
        renderer.render_to_image(&scene, BACKGROUND)
    }

    /// Lets time pass for `monitor` until something happens.
    fn wait_for_event(monitor: &mut DeviceMonitor, now: &mut Instant) -> DeviceEvent {
        loop {
            if let Some(event) = monitor.poll(*now) {
                return event;
            }
            *now += Duration::from_millis(50);
        }
    }

    #[test]
    fn windows_draw_the_same_after_their_device_was_removed() -> Result<()> {
        let devices = DirectXDevices::new_removable()?;
        let removable = devices.removable.clone().context("a removable device")?;
        let shared = Arc::new(SharedDevices::new(Some(devices), None));
        let mut monitor = DeviceMonitor::new(shared.clone());
        let mut now = Instant::now();
        assert_eq!(monitor.poll(now), None);

        let windows = [HiddenWindow::new()?, HiddenWindow::new()?];
        let mut renderers = windows.each_ref().map(|window| renderer(window, &shared));
        let mut before = Vec::new();
        for renderer in &mut renderers {
            renderer.resize(size(DevicePixels(SIDE), DevicePixels(SIDE)));
            assert_eq!(renderer.prepare_frame(), FrameReadiness::Ready);
            before.push(picture(renderer)?);
        }
        assert!(before[0].as_bytes().iter().any(|byte| *byte != 0));

        // SAFETY: only makes the calls of this device fail.
        unsafe { removable.RemoveDevice() };
        // One window is in the middle of a frame, the other about to start one.
        let atlas = renderers[0].sprite_atlas();
        let scene = paint(atlas.as_ref())?.context("the tile is still there")?;
        renderers[0].draw(&scene, BACKGROUND)?;
        for renderer in &mut renderers {
            assert_eq!(renderer.prepare_frame(), FrameReadiness::Unavailable);
            assert!(paint(renderer.sprite_atlas().as_ref())?.is_none());
            assert!(renderer.gpu_specs().is_none());
        }
        // Opened while there is no device.
        let late_window = HiddenWindow::new()?;
        let mut late = renderer(&late_window, &shared);
        late.resize(size(DevicePixels(SIDE), DevicePixels(SIDE)));
        assert_eq!(late.prepare_frame(), FrameReadiness::Unavailable);

        assert_eq!(monitor.poll(now), Some(DeviceEvent::Changed));
        assert_eq!(renderers[0].prepare_frame(), FrameReadiness::Unavailable);
        assert_eq!(wait_for_event(&mut monitor, &mut now), DeviceEvent::Changed);

        for renderer in renderers.iter_mut().chain([&mut late]) {
            assert_eq!(renderer.prepare_frame(), FrameReadiness::Recreated);
            assert_eq!(picture(renderer)?.as_bytes(), before[0].as_bytes());
            assert_eq!(renderer.prepare_frame(), FrameReadiness::Ready);
        }
        assert_eq!(wait_for_event(&mut monitor, &mut now), DeviceEvent::Repaint);
        Ok(())
    }

    #[test]
    fn devices_that_a_window_rejects_are_replaced_once() -> Result<()> {
        let shared = Arc::new(SharedDevices::new(Some(DirectXDevices::new()?), None));
        let mut monitor = DeviceMonitor::new(shared.clone());
        let mut now = Instant::now();
        shared.reject(shared.generation());
        assert_eq!(monitor.poll(now), Some(DeviceEvent::Changed));
        assert_eq!(wait_for_event(&mut monitor, &mut now), DeviceEvent::Changed);
        assert!(shared.current().devices.is_some());
        assert_eq!(wait_for_event(&mut monitor, &mut now), DeviceEvent::Repaint);
        Ok(())
    }

    /// As it is when a window can't be opened on a machine whose driver fails.
    #[test]
    fn a_session_without_devices_gets_them_later() -> Result<()> {
        let shared = Arc::new(SharedDevices::new(None, None));
        let mut monitor = DeviceMonitor::new(shared.clone());
        let window = HiddenWindow::new()?;
        let mut renderer = renderer(&window, &shared);
        assert_eq!(renderer.prepare_frame(), FrameReadiness::Unavailable);
        renderer.draw(&Scene::default(), BACKGROUND)?;
        let mut now = Instant::now();
        assert_eq!(wait_for_event(&mut monitor, &mut now), DeviceEvent::Changed);
        assert_eq!(renderer.prepare_frame(), FrameReadiness::Recreated);
        picture(&mut renderer)?;
        Ok(())
    }
}
