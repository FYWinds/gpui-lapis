use anyhow::{Context, Result};
use gpui::GpuSpecs;
use gpui_util::ResultExt;
use windows::Win32::{
    Foundation::HMODULE,
    Graphics::{
        Direct3D::{
            D3D_DRIVER_TYPE_UNKNOWN, D3D_FEATURE_LEVEL, D3D_FEATURE_LEVEL_10_1,
            D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1,
        },
        Direct3D11::{
            D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_CREATE_DEVICE_DEBUG,
            D3D11_FEATURE_D3D10_X_HARDWARE_OPTIONS, D3D11_FEATURE_DATA_D3D10_X_HARDWARE_OPTIONS,
            D3D11_SDK_VERSION, D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext,
        },
        Dxgi::{
            CreateDXGIFactory2, DXGI_ADAPTER_DESC1, DXGI_ADAPTER_FLAG_SOFTWARE,
            DXGI_CREATE_FACTORY_DEBUG, DXGI_CREATE_FACTORY_FLAGS, DXGI_ERROR_NOT_FOUND,
            IDXGIAdapter1, IDXGIDevice, IDXGIFactory6,
        },
    },
};
use windows::core::Interface;

use crate::recovery::AdapterScope;

/// Tells GPUs apart also after their driver was restarted, which gives them a
/// new LUID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AdapterIdentity {
    vendor: u32,
    device: u32,
    subsystem: u32,
    revision: u32,
}

impl AdapterIdentity {
    fn of(desc: &DXGI_ADAPTER_DESC1) -> Self {
        Self {
            vendor: desc.VendorId,
            device: desc.DeviceId,
            subsystem: desc.SubSysId,
            revision: desc.Revision,
        }
    }
}

/// How well an adapter suits, worst first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum AdapterRank {
    /// Renders on the CPU.
    Software,
    Hardware,
    /// The GPU that Windows lists first when the app starts.
    Preferred,
}

impl AdapterRank {
    fn of(
        identity: AdapterIdentity,
        is_software: bool,
        preferred: Option<AdapterIdentity>,
    ) -> Self {
        if is_software {
            Self::Software
        } else if preferred.is_none_or(|preferred| preferred == identity) {
            Self::Preferred
        } else {
            Self::Hardware
        }
    }
}

#[derive(Clone)]
pub(crate) struct DirectXDevices {
    pub(crate) adapter: IDXGIAdapter1,
    pub(crate) dxgi_factory: IDXGIFactory6,
    pub(crate) device: ID3D11Device,
    pub(crate) device_context: ID3D11DeviceContext,
    pub(crate) identity: AdapterIdentity,
    pub(crate) is_software: bool,
    #[cfg(feature = "device-loss-simulation")]
    pub(crate) removable: Option<windows::Win32::Graphics::Direct3D12::ID3D12Device5>,
}

impl DirectXDevices {
    /// Creates a device on the first adapter that supports GPUI's feature level.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub(crate) fn new() -> Result<Self> {
        Self::create(AdapterScope::Any, None)
    }

    /// Creates a device on the first adapter within `scope` that supports
    /// GPUI's feature level.
    pub(crate) fn create(scope: AdapterScope, preferred: Option<AdapterIdentity>) -> Result<Self> {
        #[cfg(feature = "device-loss-simulation")]
        let hardware_fails = crate::simulation::begin_attempt()?;

        let debug_layer_available = check_debug_layer_available();
        let dxgi_factory =
            get_dxgi_factory(debug_layer_available).context("Creating DXGI factory")?;
        let mut failure = None;
        for (adapter, desc) in adapters(&dxgi_factory)? {
            let identity = AdapterIdentity::of(&desc);
            let is_software = is_software(&desc);
            if !scope.includes(AdapterRank::of(identity, is_software, preferred)) {
                continue;
            }
            let name = adapter_name(&desc);
            let created = create_device(&adapter, debug_layer_available);
            #[cfg(feature = "device-loss-simulation")]
            let created = created.and_then(|created| {
                anyhow::ensure!(is_software || !hardware_fails, "simulated failure");
                Ok(created)
            });
            match created {
                Ok(created) => {
                    log::info!(
                        "Created a Direct3D {} device on {name}, driver {}",
                        feature_level_name(created.feature_level),
                        driver_version(&adapter).as_deref().unwrap_or("unknown"),
                    );
                    return Ok(Self {
                        adapter,
                        dxgi_factory,
                        device: created.device,
                        device_context: created.device_context,
                        identity,
                        is_software,
                        #[cfg(feature = "device-loss-simulation")]
                        removable: created.removable,
                    });
                }
                Err(error) => {
                    log::warn!("Can't create a Direct3D 11 device on {name}: {error:#}");
                    failure = Some(error.context(format!("Creating a device on {name}")));
                }
            }
        }
        Err(failure.unwrap_or_else(|| anyhow::anyhow!("No graphics adapter to use ({scope:?})")))
    }

    /// Creates a device that a test can remove, on the first adapter.
    #[cfg(all(test, feature = "device-loss-simulation"))]
    pub(crate) fn new_removable() -> Result<Self> {
        let dxgi_factory = get_dxgi_factory(false)?;
        let (adapter, desc) = adapters(&dxgi_factory)?
            .into_iter()
            .next()
            .context("No graphics adapter")?;
        let created = crate::simulation::create_removable_device(&adapter)?;
        Ok(Self {
            adapter,
            dxgi_factory,
            device: created.device,
            device_context: created.device_context,
            identity: AdapterIdentity::of(&desc),
            is_software: is_software(&desc),
            removable: created.removable,
        })
    }

    pub(crate) fn rank(&self, preferred: Option<AdapterIdentity>) -> AdapterRank {
        AdapterRank::of(self.identity, self.is_software, preferred)
    }

    pub(crate) fn name(&self) -> String {
        // SAFETY: the call only returns a value.
        let desc = unsafe { self.adapter.GetDesc1() };
        desc.map_or_else(
            |_| "an unknown adapter".to_owned(),
            |desc| adapter_name(&desc),
        )
    }

    pub(crate) fn specs(&self) -> Result<GpuSpecs> {
        // SAFETY: the call only returns a value.
        let desc = unsafe { self.adapter.GetDesc1() }?;
        let driver_name = match desc.VendorId {
            0x10DE => "NVIDIA Corporation".to_string(),
            0x1002 => "AMD Corporation".to_string(),
            0x8086 => "Intel Corporation".to_string(),
            id => format!("Unknown Vendor (ID: {:#X})", id),
        };
        Ok(GpuSpecs {
            is_software_emulated: self.is_software,
            device_name: adapter_name(&desc),
            driver_name,
            driver_info: driver_version(&self.adapter)
                .unwrap_or_else(|| "Unknown Driver".to_string()),
        })
    }

    /// Fails with the reason if the device was lost.
    pub(crate) fn check(&self) -> windows::core::Result<()> {
        // SAFETY: a device can be asked at any time, from any thread.
        unsafe { self.device.GetDeviceRemovedReason() }
    }
}

/// The GPU that Windows lists first, if there is one.
pub(crate) fn preferred_adapter() -> Result<Option<AdapterIdentity>> {
    let factory = get_dxgi_factory(false).context("Creating DXGI factory")?;
    Ok(adapters(&factory)?
        .iter()
        .map(|(_, desc)| desc)
        .find(|desc| !is_software(desc))
        .map(AdapterIdentity::of))
}

fn adapters(factory: &IDXGIFactory6) -> Result<Vec<(IDXGIAdapter1, DXGI_ADAPTER_DESC1)>> {
    let mut adapters = Vec::new();
    for index in 0.. {
        // SAFETY: both calls only return new objects and values.
        let adapter = match unsafe { factory.EnumAdapters1(index) } {
            Ok(adapter) => adapter,
            Err(error) if error.code() == DXGI_ERROR_NOT_FOUND => break,
            Err(error) => return Err(error).context("Listing the graphics adapters"),
        };
        let desc = unsafe { adapter.GetDesc1() }.context("Describing a graphics adapter")?;
        adapters.push((adapter, desc));
    }
    Ok(adapters)
}

fn is_software(desc: &DXGI_ADAPTER_DESC1) -> bool {
    desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0
}

fn adapter_name(desc: &DXGI_ADAPTER_DESC1) -> String {
    String::from_utf16_lossy(&desc.Description)
        .trim_matches(char::from(0))
        .to_string()
}

fn driver_version(adapter: &IDXGIAdapter1) -> Option<String> {
    // SAFETY: the call only returns a value.
    let version = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }.ok()?;
    Some(format!(
        "{}.{}.{}.{}",
        version >> 48,
        (version >> 32) & 0xFFFF,
        (version >> 16) & 0xFFFF,
        version & 0xFFFF
    ))
}

fn feature_level_name(level: D3D_FEATURE_LEVEL) -> &'static str {
    match level {
        D3D_FEATURE_LEVEL_11_1 => "11.1",
        D3D_FEATURE_LEVEL_11_0 => "11.0",
        D3D_FEATURE_LEVEL_10_1 => "10.1",
        _ => "unknown",
    }
}

#[inline]
fn check_debug_layer_available() -> bool {
    #[cfg(debug_assertions)]
    {
        use windows::Win32::Graphics::Dxgi::{DXGIGetDebugInterface1, IDXGIInfoQueue};

        unsafe { DXGIGetDebugInterface1::<IDXGIInfoQueue>(0) }
            .log_err()
            .is_some()
    }
    #[cfg(not(debug_assertions))]
    {
        false
    }
}

#[inline]
fn get_dxgi_factory(debug_layer_available: bool) -> Result<IDXGIFactory6> {
    let factory_flag = if debug_layer_available {
        DXGI_CREATE_FACTORY_DEBUG
    } else {
        #[cfg(debug_assertions)]
        log::warn!(
            "Failed to get DXGI debug interface. DirectX debugging features will be disabled."
        );
        DXGI_CREATE_FACTORY_FLAGS::default()
    };
    unsafe { Ok(CreateDXGIFactory2(factory_flag)?) }
}

/// 4x MSAA is required for Direct3D Feature Level 10.1 or better.
pub(crate) const FEATURE_LEVELS: [D3D_FEATURE_LEVEL; 3] = [
    D3D_FEATURE_LEVEL_11_1,
    D3D_FEATURE_LEVEL_11_0,
    D3D_FEATURE_LEVEL_10_1,
];

pub(crate) struct CreatedDevice {
    pub(crate) device: ID3D11Device,
    pub(crate) device_context: ID3D11DeviceContext,
    pub(crate) feature_level: D3D_FEATURE_LEVEL,
    #[cfg(feature = "device-loss-simulation")]
    pub(crate) removable: Option<windows::Win32::Graphics::Direct3D12::ID3D12Device5>,
}

fn create_device(adapter: &IDXGIAdapter1, debug_layer_available: bool) -> Result<CreatedDevice> {
    #[cfg(feature = "device-loss-simulation")]
    if crate::simulation::wants_removable_devices() {
        return crate::simulation::create_removable_device(adapter);
    }
    let created = create_d3d11_device(adapter, debug_layer_available)?;

    let mut data = D3D11_FEATURE_DATA_D3D10_X_HARDWARE_OPTIONS::default();
    unsafe {
        created
            .device
            .CheckFeatureSupport(
                D3D11_FEATURE_D3D10_X_HARDWARE_OPTIONS,
                &mut data as *mut _ as _,
                std::mem::size_of::<D3D11_FEATURE_DATA_D3D10_X_HARDWARE_OPTIONS>() as u32,
            )
            .context("Checking GPU device feature support")?;
    }
    anyhow::ensure!(
        data.ComputeShaders_Plus_RawAndStructuredBuffers_Via_Shader_4_x
            .as_bool(),
        "Required feature StructuredBuffer is not supported by GPU/driver"
    );
    Ok(created)
}

fn create_d3d11_device(
    adapter: &IDXGIAdapter1,
    debug_layer_available: bool,
) -> Result<CreatedDevice> {
    let mut device: Option<ID3D11Device> = None;
    let mut device_context: Option<ID3D11DeviceContext> = None;
    let mut feature_level = D3D_FEATURE_LEVEL::default();
    let device_flags = if debug_layer_available {
        D3D11_CREATE_DEVICE_BGRA_SUPPORT | D3D11_CREATE_DEVICE_DEBUG
    } else {
        D3D11_CREATE_DEVICE_BGRA_SUPPORT
    };
    unsafe {
        D3D11CreateDevice(
            adapter,
            D3D_DRIVER_TYPE_UNKNOWN,
            HMODULE::default(),
            device_flags,
            Some(&FEATURE_LEVELS),
            D3D11_SDK_VERSION,
            Some(&mut device),
            Some(&mut feature_level),
            Some(&mut device_context),
        )?;
    }
    Ok(CreatedDevice {
        device: device.context("no device was returned")?,
        device_context: device_context.context("no device context was returned")?,
        feature_level,
        #[cfg(feature = "device-loss-simulation")]
        removable: None,
    })
}
