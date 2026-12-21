//! Vulkan buffer allocation with zero-copy unified memory on APUs and staging fallback on dGPUs.
use super::context::VulkanContext;
use ash::vk;
use std::sync::Arc;

pub(crate) struct GpuBuffer {
    ctx: Arc<VulkanContext>,
    pub raw: vk::Buffer,
    memory: vk::DeviceMemory,
    pub bytes: usize,
    mapped: *mut u8,
    pub host_visible: bool,
}

// Safety: OxideRF uses GpuBuffer through &mut Pipeline / single-owner synchronized access.
unsafe impl Send for GpuBuffer {}
unsafe impl Sync for GpuBuffer {}

impl GpuBuffer {
    /// Allocate a storage buffer. When `host_access` is true (or on unified-memory APUs),
    /// prefer `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` for zero-copy CPU access.
    pub(crate) fn new(
        ctx: &Arc<VulkanContext>,
        bytes: usize,
        host_access: bool,
    ) -> Result<Self, String> {
        let size = bytes.max(4) as vk::DeviceSize;
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let raw = unsafe { ctx.device.create_buffer(&info, None) }.map_err(|e| e.to_string())?;
        let req = unsafe { ctx.device.get_buffer_memory_requirements(raw) };

        let preferred_flags = if ctx.unified_memory || host_access {
            [
                vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ]
        } else {
            [
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ]
        };

        let (mem_type, flags) = preferred_flags
            .iter()
            .find_map(|&f| ctx.find_memory_type(req.memory_type_bits, f).map(|idx| (idx, f)))
            .ok_or_else(|| "No suitable Vulkan memory type found for buffer".to_string())?;

        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = unsafe { ctx.device.allocate_memory(&alloc, None) }.map_err(|e| {
            unsafe { ctx.device.destroy_buffer(raw, None) };
            e.to_string()
        })?;
        unsafe { ctx.device.bind_buffer_memory(raw, memory, 0) }.map_err(|e| {
            unsafe {
                ctx.device.destroy_buffer(raw, None);
                ctx.device.free_memory(memory, None);
            }
            e.to_string()
        })?;

        let host_visible = flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        let mapped = if host_visible {
            unsafe {
                ctx.device
                    .map_memory(memory, 0, req.size, vk::MemoryMapFlags::empty())
            }
            .map_err(|e| {
                unsafe {
                    ctx.device.destroy_buffer(raw, None);
                    ctx.device.free_memory(memory, None);
                }
                e.to_string()
            })? as *mut u8
        } else {
            std::ptr::null_mut()
        };

        Ok(Self {
            ctx: ctx.clone(),
            raw,
            memory,
            bytes: size as usize,
            mapped,
            host_visible,
        })
    }

    pub(crate) fn from_slice<T: Copy>(ctx: &Arc<VulkanContext>, data: &[T]) -> Result<Self, String> {
        let bytes = std::mem::size_of_val(data);
        let buf = Self::new(ctx, bytes, ctx.unified_memory)?;
        buf.write_slice(data, 0)?;
        Ok(buf)
    }

    pub(crate) fn write_slice<T: Copy>(&self, data: &[T], byte_offset: usize) -> Result<(), String> {
        let byte_len = std::mem::size_of_val(data);
        if byte_len == 0 {
            return Ok(());
        }
        if byte_offset + byte_len > self.bytes {
            return Err("Vulkan buffer write out of bounds".into());
        }
        if self.host_visible {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr() as *const u8,
                    self.mapped.add(byte_offset),
                    byte_len,
                );
            }
            return Ok(());
        }
        let staging = Self::new(&self.ctx, byte_len, true)?;
        staging.write_slice(data, 0)?;
        let region = vk::BufferCopy::default()
            .src_offset(0)
            .dst_offset(byte_offset as vk::DeviceSize)
            .size(byte_len as vk::DeviceSize);
        self.ctx.submit_sync(|dev, cmd| unsafe {
            dev.cmd_copy_buffer(cmd, staging.raw, self.raw, &[region]);
        })
    }

    pub(crate) fn read_slice<T: Copy>(&self, out: &mut [T], byte_offset: usize) -> Result<(), String> {
        let byte_len = std::mem::size_of_val(out);
        if byte_len == 0 {
            return Ok(());
        }
        if byte_offset + byte_len > self.bytes {
            return Err("Vulkan buffer read out of bounds".into());
        }
        if self.host_visible {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.mapped.add(byte_offset),
                    out.as_mut_ptr() as *mut u8,
                    byte_len,
                );
            }
            return Ok(());
        }
        let staging = Self::new(&self.ctx, byte_len, true)?;
        let region = vk::BufferCopy::default()
            .src_offset(byte_offset as vk::DeviceSize)
            .dst_offset(0)
            .size(byte_len as vk::DeviceSize);
        self.ctx.submit_sync(|dev, cmd| unsafe {
            dev.cmd_copy_buffer(cmd, self.raw, staging.raw, &[region]);
        })?;
        staging.read_slice(out, 0)
    }

    pub(crate) fn fill_zero(&self) -> Result<(), String> {
        if self.host_visible {
            unsafe {
                std::ptr::write_bytes(self.mapped, 0, self.bytes);
            }
            return Ok(());
        }
        let aligned = (self.bytes & !3usize) as vk::DeviceSize;
        if aligned == 0 {
            return Ok(());
        }
        self.ctx.submit_sync(|dev, cmd| unsafe {
            dev.cmd_fill_buffer(cmd, self.raw, 0, aligned, 0);
        })
    }

    pub(crate) fn copy_from(&self, src: &GpuBuffer, bytes: usize) -> Result<(), String> {
        let region = vk::BufferCopy::default().size(bytes as vk::DeviceSize);
        self.ctx.submit_sync(|dev, cmd| unsafe {
            dev.cmd_copy_buffer(cmd, src.raw, self.raw, &[region]);
        })
    }
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        unsafe {
            if self.host_visible && !self.mapped.is_null() {
                self.ctx.device.unmap_memory(self.memory);
            }
            self.ctx.device.destroy_buffer(self.raw, None);
            self.ctx.device.free_memory(self.memory, None);
        }
    }
}
