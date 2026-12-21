//! Reusable Vulkan compute pipeline, descriptor set, push constant, and barrier helpers.
use super::context::VulkanContext;
use super::memory::GpuBuffer;
use ash::vk;
use std::sync::Arc;

pub(crate) struct ComputeKernel {
    ctx: Arc<VulkanContext>,
    desc_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    desc_set: vk::DescriptorSet,
    push_size: u32,
}

unsafe impl Send for ComputeKernel {}
unsafe impl Sync for ComputeKernel {}

impl ComputeKernel {
    pub(crate) fn new(
        ctx: &Arc<VulkanContext>,
        spv_bytes: &[u8],
        bindings: &[&GpuBuffer],
        push_size: u32,
    ) -> Result<Self, String> {
        // Ensure SPIR-V word alignment even if include_bytes! lands on an odd address.
        let chunks = spv_bytes.chunks_exact(4);
        if !chunks.remainder().is_empty() {
            return Err("Invalid SPIR-V byte length".into());
        }
        let mut words = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }

        let module_info = vk::ShaderModuleCreateInfo::default().code(&words);
        let module = unsafe { ctx.device.create_shader_module(&module_info, None) }
            .map_err(|e| format!("Failed to create shader module: {e}"))?;

        let layout_bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..bindings.len())
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let desc_layout_info =
            vk::DescriptorSetLayoutCreateInfo::default().bindings(&layout_bindings);
        let desc_layout = unsafe {
            ctx.device
                .create_descriptor_set_layout(&desc_layout_info, None)
        }
        .map_err(|e| {
            unsafe { ctx.device.destroy_shader_module(module, None) };
            e.to_string()
        })?;

        let push_ranges = if push_size > 0 {
            vec![vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(push_size)]
        } else {
            Vec::new()
        };
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&desc_layout))
            .push_constant_ranges(&push_ranges);
        let layout = unsafe { ctx.device.create_pipeline_layout(&layout_info, None) }.map_err(
            |e| {
                unsafe {
                    ctx.device.destroy_descriptor_set_layout(desc_layout, None);
                    ctx.device.destroy_shader_module(module, None);
                }
                e.to_string()
            },
        )?;

        let entry = std::ffi::CStr::from_bytes_with_nul(b"main\0").unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(entry);
        let cp_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        let pipeline = unsafe {
            ctx.device
                .create_compute_pipelines(vk::PipelineCache::null(), &[cp_info], None)
        }
        .map_err(|(_, e)| {
            unsafe {
                ctx.device.destroy_pipeline_layout(layout, None);
                ctx.device.destroy_descriptor_set_layout(desc_layout, None);
                ctx.device.destroy_shader_module(module, None);
            }
            e.to_string()
        })?[0];

        unsafe { ctx.device.destroy_shader_module(module, None) };

        let alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(ctx.descriptor_pool)
            .set_layouts(std::slice::from_ref(&desc_layout));
        let desc_set =
            unsafe { ctx.device.allocate_descriptor_sets(&alloc) }.map_err(|e| e.to_string())?[0];

        let kernel = Self {
            ctx: ctx.clone(),
            desc_layout,
            layout,
            pipeline,
            desc_set,
            push_size,
        };
        kernel.bind_all(bindings);
        Ok(kernel)
    }

    pub(crate) fn bind_all(&self, bindings: &[&GpuBuffer]) {
        let infos: Vec<vk::DescriptorBufferInfo> = bindings
            .iter()
            .map(|b| {
                vk::DescriptorBufferInfo::default()
                    .buffer(b.raw)
                    .offset(0)
                    .range(vk::WHOLE_SIZE)
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.desc_set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(info))
            })
            .collect();
        unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };
    }

    pub(crate) fn rebind(&self, binding: u32, buf: &GpuBuffer) {
        let info = vk::DescriptorBufferInfo::default()
            .buffer(buf.raw)
            .offset(0)
            .range(vk::WHOLE_SIZE);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.desc_set)
            .dst_binding(binding)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&info));
        unsafe { self.ctx.device.update_descriptor_sets(&[write], &[]) };
    }

    pub(crate) fn dispatch(
        &self,
        dev: &ash::Device,
        cmd: vk::CommandBuffer,
        groups: [u32; 3],
        push: &[u8],
    ) {
        unsafe {
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[self.desc_set],
                &[],
            );
            if self.push_size > 0 && !push.is_empty() {
                dev.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            }
            dev.cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
        }
    }
}

impl Drop for ComputeKernel {
    fn drop(&mut self) {
        unsafe {
            self.ctx.device.destroy_pipeline(self.pipeline, None);
            self.ctx.device.destroy_pipeline_layout(self.layout, None);
            self.ctx
                .device
                .destroy_descriptor_set_layout(self.desc_layout, None);
        }
    }
}

/// Emit a compute-to-compute memory barrier inside a recorded command buffer.
pub(crate) fn compute_barrier(dev: &ash::Device, cmd: vk::CommandBuffer) {
    let barrier = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
    unsafe {
        dev.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[barrier],
            &[],
            &[],
        );
    }
}

/// Emit a transfer-to-compute memory barrier (e.g. after `cmd_fill_buffer`).
pub(crate) fn transfer_to_compute_barrier(dev: &ash::Device, cmd: vk::CommandBuffer) {
    let barrier = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
    unsafe {
        dev.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[barrier],
            &[],
            &[],
        );
    }
}

/// Cast a `#[repr(C)]` push-constant struct to raw bytes.
pub(crate) fn push_bytes<T: Copy>(value: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(value as *const T as *const u8, std::mem::size_of::<T>()) }
}
