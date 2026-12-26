//! Find a GPU adapter and open a headless compute device.

use std::{collections::HashMap, error::Error, fmt, sync::Arc};

/// Why a GPU device could not be opened.
#[derive(Debug)]
pub enum OpenError {
    /// The course selects no backend for this operating system.
    UnsupportedPlatform,
    /// wgpu found no adapter on the selected backends.
    Adapter(wgpu::RequestAdapterError),
    /// wgpu could not create the device and queue.
    Device(wgpu::RequestDeviceError),
}

impl fmt::Display for OpenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedPlatform => {
                f.write_str("the GPU lessons need macOS (Metal), Linux (Vulkan) or Windows")
            }
            Self::Adapter(error) => write!(f, "selecting a GPU adapter: {error}"),
            Self::Device(error) => write!(f, "opening the GPU device: {error}"),
        }
    }
}

impl Error for OpenError {}

/// The wgpu backends the course may select when built for this operating system:
/// Metal on macOS, Vulkan on Linux, Vulkan or Direct3D 12 on Windows, none elsewhere.
const BACKENDS: wgpu::Backends = if cfg!(target_os = "macos") {
    wgpu::Backends::METAL
} else if cfg!(target_os = "linux") {
    wgpu::Backends::VULKAN
} else if cfg!(target_os = "windows") {
    wgpu::Backends::VULKAN.union(wgpu::Backends::DX12)
} else {
    wgpu::Backends::empty()
};

/// A headless GPU device and its queue.
pub struct Gpu {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    adapter_info: wgpu::AdapterInfo,
    pub(crate) identity: Arc<()>,
    pub(crate) pipelines: HashMap<&'static str, wgpu::ComputePipeline>,
}

impl Gpu {
    /// Open a device on this platform's backend with the default limits and no
    /// optional features.
    pub fn new() -> Result<Self, OpenError> {
        if BACKENDS.is_empty() {
            return Err(OpenError::UnsupportedPlatform);
        }
        pollster::block_on(Self::open())
    }

    async fn open() -> Result<Self, OpenError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: BACKENDS,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                // Rank hardware GPUs before a CPU implementation such as lavapipe.
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(OpenError::Adapter)?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await
            .map_err(OpenError::Device)?;
        Ok(Self {
            device,
            queue,
            adapter_info: adapter.get_info(),
            identity: Arc::new(()),
            pipelines: HashMap::new(),
        })
    }

    /// Identifying information about the selected adapter.
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.adapter_info
    }

    /// Submit an empty batch, then wait for it.
    pub fn check_queue(&self) -> Result<(), wgpu::PollError> {
        self.queue.submit([]);
        self.wait()
    }

    /// Wait for submitted work to finish.
    pub fn wait(&self) -> Result<(), wgpu::PollError> {
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        Ok(())
    }
}
