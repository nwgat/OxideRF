//! Vulkan instance, device selection, and APU/dGPU capability probing.
use ash::{vk, Device, Entry, Instance};
use std::ffi::CStr;
use std::sync::Arc;

/// Enumerate Vulkan GPU device names matching `VHS_GPU_DEVICE` indexing.
pub fn devices() -> Vec<String> {
    let Ok(entry) = (unsafe { Entry::load() }) else {
        return Vec::new();
    };
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
    let info = vk::InstanceCreateInfo::default().application_info(&app);
    let Ok(instance) = (unsafe { entry.create_instance(&info, None) }) else {
        return Vec::new();
    };
    let names = unsafe { instance.enumerate_physical_devices() }
        .unwrap_or_default()
        .into_iter()
        .map(|pd| {
            let props = unsafe { instance.get_physical_device_properties(pd) };
            props
                .device_name_as_c_str()
                .ok()
                .and_then(|c| c.to_str().ok())
                .unwrap_or("Vulkan GPU")
                .to_string()
        })
        .collect();
    unsafe { instance.destroy_instance(None) };
    names
}

/// Shared Vulkan device state and memory properties.
pub(crate) struct VulkanContext {
    pub _entry: Entry,
    pub instance: Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: Device,
    pub queue: vk::Queue,
    pub queue_family: u32,
    pub command_pool: vk::CommandPool,
    pub descriptor_pool: vk::DescriptorPool,
    pub mem_props: vk::PhysicalDeviceMemoryProperties,
    /// True for integrated GPUs / APUs (e.g. Ryzen AI 9 365, Ryzen 7 5700G) where
    /// `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` enables zero-copy buffers.
    pub unified_memory: bool,
    /// Subgroup/wavefront size reported by the driver (Wave32 on RDNA 3.5/4, Wave64 on Vega).
    pub subgroup_size: u32,
    pub device_name: String,
}

impl VulkanContext {
    pub(crate) fn new() -> Result<Arc<Self>, String> {
        let index: usize = std::env::var("VHS_GPU_DEVICE")
            .unwrap_or_default()
            .parse()
            .unwrap_or(0);

        let entry = unsafe { Entry::load() }
            .map_err(|e| format!("Failed to load Vulkan loader: {e}"))?;
        let app_name = CStr::from_bytes_with_nul(b"OxideRF\0").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(app_name)
            .application_version(vk::make_api_version(0, 0, 3, 3))
            .api_version(vk::API_VERSION_1_2);
        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe { entry.create_instance(&create_info, None) }
            .map_err(|e| format!("Failed to create Vulkan instance: {e}"))?;

        let phys_devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| format!("Failed to enumerate Vulkan devices: {e}"))?;
        let physical_device = *phys_devices
            .get(index)
            .ok_or_else(|| format!("No Vulkan GPU device at index {index}"))?;

        let props = unsafe { instance.get_physical_device_properties(physical_device) };
        let device_name = props
            .device_name_as_c_str()
            .ok()
            .and_then(|c| c.to_str().ok())
            .unwrap_or("Vulkan GPU")
            .to_string();

        let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
        let mut props2 =
            vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup_props);
        unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };
        let subgroup_size = subgroup_props.subgroup_size;

        // Probe required Vulkan 1.2 features for 8/16-bit storage and 64-bit integer math.
        let mut feat12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut feat11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut features2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut feat11)
            .push_next(&mut feat12);
        unsafe { instance.get_physical_device_features2(physical_device, &mut features2) };
        if features2.features.shader_int64 == vk::FALSE {
            unsafe { instance.destroy_instance(None) };
            return Err(format!(
                "Vulkan device '{device_name}' lacks required shaderInt64 support"
            ));
        }
        if feat11.storage_buffer16_bit_access == vk::FALSE {
            unsafe { instance.destroy_instance(None) };
            return Err(format!(
                "Vulkan device '{device_name}' lacks required 16-bit storage buffer support"
            ));
        }
        if feat12.storage_buffer8_bit_access == vk::FALSE {
            unsafe { instance.destroy_instance(None) };
            return Err(format!(
                "Vulkan device '{device_name}' lacks required 8-bit storage buffer support"
            ));
        }

        let queue_families =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        // Prefer a dedicated compute queue on discrete GPUs; fall back to any compute-capable family.
        let queue_family = queue_families
            .iter()
            .enumerate()
            .find(|(_, q)| {
                q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                    && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
            })
            .or_else(|| {
                queue_families
                    .iter()
                    .enumerate()
                    .find(|(_, q)| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            })
            .map(|(i, _)| i as u32)
            .ok_or_else(|| format!("Vulkan device '{device_name}' has no compute queue"))?;

        let priorities = [1.0f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities);

        let mut enable_12 = vk::PhysicalDeviceVulkan12Features::default()
            .storage_buffer8_bit_access(true);
        let mut enable_11 = vk::PhysicalDeviceVulkan11Features::default()
            .storage_buffer16_bit_access(true);
        let enable_core = vk::PhysicalDeviceFeatures::default().shader_int64(true);
        let mut enable_features2 = vk::PhysicalDeviceFeatures2::default()
            .features(enable_core)
            .push_next(&mut enable_11)
            .push_next(&mut enable_12);

        let dev_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&queue_info))
            .push_next(&mut enable_features2);
        let device = unsafe { instance.create_device(physical_device, &dev_info, None) }
            .map_err(|e| format!("Failed to create Vulkan logical device: {e}"))?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = unsafe { device.create_command_pool(&pool_info, None) }
            .map_err(|e| format!("Failed to create Vulkan command pool: {e}"))?;

        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(512)];
        let desc_pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(128)
            .pool_sizes(&pool_sizes);
        let descriptor_pool = unsafe { device.create_descriptor_pool(&desc_pool_info, None) }
            .map_err(|e| format!("Failed to create Vulkan descriptor pool: {e}"))?;

        let mem_props =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let unified_memory = props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;

        eprintln!(
            "Vulkan GPU: {} ({}, subgroup={}, FP32 FFT)",
            device_name,
            if unified_memory {
                "unified memory"
            } else {
                "discrete"
            },
            subgroup_size
        );

        Ok(Arc::new(Self {
            _entry: entry,
            instance,
            physical_device,
            device,
            queue,
            queue_family,
            command_pool,
            descriptor_pool,
            mem_props,
            unified_memory,
            subgroup_size,
            device_name,
        }))
    }

    pub(crate) fn find_memory_type(&self, type_bits: u32, required: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.mem_props.memory_type_count).find(|&i| {
            let ok_bit = (type_bits & (1u32 << i)) != 0;
            let flags = self.mem_props.memory_types[i as usize].property_flags;
            ok_bit && flags.contains(required)
        })
    }

    /// Allocate a one-shot command buffer, execute `record`, submit, and wait on a fence.
    pub(crate) fn submit_sync<F>(&self, record: F) -> Result<(), String>
    where
        F: FnOnce(&Device, vk::CommandBuffer),
    {
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { self.device.allocate_command_buffers(&alloc) }
            .map_err(|e| e.to_string())?[0];
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            self.device
                .begin_command_buffer(cmd, &begin)
                .map_err(|e| e.to_string())?;
            record(&self.device, cmd);
            self.device
                .end_command_buffer(cmd)
                .map_err(|e| e.to_string())?;
        }
        let fence = unsafe {
            self.device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .map_err(|e| e.to_string())?;
        let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
        let res = unsafe {
            self.device
                .queue_submit(self.queue, std::slice::from_ref(&submit), fence)
                .and_then(|_| self.device.wait_for_fences(&[fence], true, u64::MAX))
        };
        unsafe {
            self.device.destroy_fence(fence, None);
            self.device.free_command_buffers(self.command_pool, &[cmd]);
        }
        res.map_err(|e| e.to_string())
    }
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
