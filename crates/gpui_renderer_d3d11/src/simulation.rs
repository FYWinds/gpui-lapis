//! Takes the graphics device away on purpose, within this process only, to see
//! how an app gets over it.
//!
//! With `GPUI_D3D11ON12` set, devices are created on top of Direct3D 12, which
//! can remove a device for real: every call then fails the way it does after a
//! driver reset. Without it the device is only taken for lost, dropped and
//! created again. `GPUI_SIMULATE_DEVICE_FAILURES` is how many attempts to
//! create a device fail from the start on.

use std::sync::{LazyLock, OnceLock};

use anyhow::{Context as _, Result};
use parking_lot::Mutex;
use windows::Win32::Graphics::{
    Direct3D::{D3D_FEATURE_LEVEL, D3D_FEATURE_LEVEL_11_0},
    Direct3D11::{D3D11_CREATE_DEVICE_BGRA_SUPPORT, ID3D11Device, ID3D11DeviceContext},
    Direct3D11on12::D3D11On12CreateDevice,
    Direct3D12::{
        CLSID_D3D12DeviceFactory, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
        D3D12_DEVICE_FACTORY_FLAG_DISALLOW_STORING_NEW_DEVICE_AS_SINGLETON, D3D12GetInterface,
        ID3D12CommandQueue, ID3D12Device5, ID3D12DeviceFactory,
    },
    Dxgi::IDXGIAdapter1,
};
use windows::core::Interface as _;

use crate::directx_devices::{CreatedDevice, FEATURE_LEVELS};

/// How a simulated loss goes.
#[derive(Clone, Copy, Debug, Default)]
pub struct SimulatedDeviceLoss {
    /// How many attempts to create a new device fail.
    pub failing_attempts: u32,
    /// How many attempts after those fail on every GPU, but not on the CPU.
    pub failing_hardware_attempts: u32,
    /// Take it for the first loss, whatever there was before.
    pub forget_history: bool,
}

#[derive(Default)]
struct Simulation {
    loss: Option<SimulatedDeviceLoss>,
    failing_attempts: u32,
    failing_hardware_attempts: u32,
}

static SIMULATION: LazyLock<Mutex<Simulation>> = LazyLock::new(|| {
    let failing_attempts = std::env::var("GPUI_SIMULATE_DEVICE_FAILURES");
    Mutex::new(Simulation {
        failing_attempts: failing_attempts
            .ok()
            .and_then(|count| count.parse().ok())
            .unwrap_or(0),
        ..Simulation::default()
    })
});

/// Has the graphics device get lost before the next frame.
pub fn simulate_device_loss(loss: SimulatedDeviceLoss) {
    SIMULATION.lock().loss = Some(loss);
}

pub(crate) fn take_loss() -> Option<SimulatedDeviceLoss> {
    let mut simulation = SIMULATION.lock();
    let loss = simulation.loss.take()?;
    simulation.failing_attempts = loss.failing_attempts;
    simulation.failing_hardware_attempts = loss.failing_hardware_attempts;
    Some(loss)
}

/// Fails if this attempt to create a device has to. Otherwise returns whether
/// it has to on every GPU.
pub(crate) fn begin_attempt() -> Result<bool> {
    let mut simulation = SIMULATION.lock();
    if simulation.failing_attempts > 0 {
        simulation.failing_attempts -= 1;
        anyhow::bail!("simulated failure");
    }
    let hardware_fails = simulation.failing_hardware_attempts > 0;
    if hardware_fails {
        simulation.failing_hardware_attempts -= 1;
    }
    Ok(hardware_fails)
}

/// Whether devices are to be created on top of Direct3D 12.
pub(crate) fn wants_removable_devices() -> bool {
    static IS_WANTED: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("GPUI_D3D11ON12").is_some());
    *IS_WANTED
}

/// Creates a Direct3D 11 device that can be removed.
pub(crate) fn create_removable_device(adapter: &IDXGIAdapter1) -> Result<CreatedDevice> {
    // Direct3D 12 otherwise has one device per adapter, which stays removed
    // for as long as anything holds on to it.
    static FACTORY: OnceLock<ID3D12DeviceFactory> = OnceLock::new();
    let factory = match FACTORY.get() {
        Some(factory) => factory,
        None => {
            let mut factory = None;
            // SAFETY: the call only writes to `factory`.
            unsafe { D3D12GetInterface(&CLSID_D3D12DeviceFactory, &mut factory) }
                .context("Getting the Direct3D 12 device factory")?;
            let factory: ID3D12DeviceFactory = factory.context("no device factory")?;
            // SAFETY: nobody else has the factory yet.
            unsafe {
                factory.SetFlags(D3D12_DEVICE_FACTORY_FLAG_DISALLOW_STORING_NEW_DEVICE_AS_SINGLETON)
            }
            .context("Setting up the Direct3D 12 device factory")?;
            FACTORY.get_or_init(|| factory)
        }
    };

    let mut removable: Option<ID3D12Device5> = None;
    let mut device: Option<ID3D11Device> = None;
    let mut device_context: Option<ID3D11DeviceContext> = None;
    let mut feature_level = D3D_FEATURE_LEVEL::default();
    let desc = D3D12_COMMAND_QUEUE_DESC {
        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
        ..D3D12_COMMAND_QUEUE_DESC::default()
    };
    // SAFETY: the calls only write to the options passed to them, and the
    // Direct3D 11 device keeps what it is built on.
    unsafe {
        factory
            .CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, &mut removable)
            .context("Creating a Direct3D 12 device")?;
        let removable = removable.as_ref().context("no Direct3D 12 device")?;
        let queue: ID3D12CommandQueue = removable
            .CreateCommandQueue(&desc)
            .context("Creating a command queue")?;
        D3D11On12CreateDevice(
            removable,
            D3D11_CREATE_DEVICE_BGRA_SUPPORT.0,
            Some(&FEATURE_LEVELS),
            Some(&[Some(queue.cast()?)]),
            0,
            Some(&mut device),
            Some(&mut device_context),
            Some(&mut feature_level),
        )
        .context("Creating a Direct3D 11 device on Direct3D 12")?;
    }
    Ok(CreatedDevice {
        device: device.context("no device was returned")?,
        device_context: device_context.context("no device context was returned")?,
        feature_level,
        removable,
    })
}
