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
        if let Some(reason) = self.loss() {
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
    fn loss(&self) -> Option<String> {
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
