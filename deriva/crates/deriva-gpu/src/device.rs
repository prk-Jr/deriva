//! Find a Metal adapter and open a headless compute device.

use std::{collections::HashMap, error::Error, fmt, sync::Arc};

/// Why a Metal device could not be opened.
#[derive(Debug)]
pub enum OpenError {
    /// This course targets native macOS.
    UnsupportedPlatform,
    /// wgpu could not select a Metal adapter.
    Adapter(wgpu::RequestAdapterError),
    /// wgpu could not create the device and queue.
    Device(wgpu::RequestDeviceError),
}

impl fmt::Display for OpenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedPlatform => f.write_str("the GPU lessons require macOS with Metal"),
            Self::Adapter(error) => write!(f, "selecting Metal adapter: {error}"),
            Self::Device(error) => write!(f, "opening Metal device: {error}"),
        }
    }
}

impl Error for OpenError {}

/// A headless Metal device and its queue.
pub struct Gpu {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    adapter_info: wgpu::AdapterInfo,
    pub(crate) identity: Arc<()>,
    pub(crate) pipelines: HashMap<&'static str, wgpu::ComputePipeline>,
}

impl Gpu {
    /// Open a Metal device with the default limits and no optional features.
    pub fn new() -> Result<Self, OpenError> {
        if !cfg!(target_os = "macos") {
            return Err(OpenError::UnsupportedPlatform);
        }
        pollster::block_on(Self::open())
    }

    async fn open() -> Result<Self, OpenError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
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
