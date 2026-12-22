//! Unified GPU pipeline dispatch across OpenCL (default) and optional Vulkan backends.
use crate::gpu::RefinedField;
use crate::native::Rf;

type Intervals = Vec<(usize, usize)>;

pub(crate) enum FieldUpload {
    OpenCl(crate::gpu::FieldUpload),
    #[cfg(feature = "vulkan")]
    Vulkan(crate::gpu_vulkan::FieldUpload),
}

pub(crate) enum GpuPipeline {
    OpenCl(Box<crate::gpu::Pipeline>),
    #[cfg(feature = "vulkan")]
    Vulkan(Box<crate::gpu_vulkan::Pipeline>),
}

impl GpuPipeline {
    pub(crate) fn new_opencl(fs: f64, monitor: bool, colour: bool) -> Result<Self, String> {
        Ok(Self::OpenCl(Box::new(if monitor && !colour {
            crate::gpu::Pipeline::new_monitor(fs)?
        } else if monitor {
            crate::gpu::Pipeline::new_colour_monitor(fs)?
        } else {
            crate::gpu::Pipeline::new(fs)?
        })))
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn new_vulkan(fs: f64, monitor: bool, colour: bool) -> Result<Self, String> {
        Ok(Self::Vulkan(Box::new(if monitor && !colour {
            crate::gpu_vulkan::Pipeline::new_monitor(fs)?
        } else if monitor {
            crate::gpu_vulkan::Pipeline::new_colour_monitor(fs)?
        } else {
            crate::gpu_vulkan::Pipeline::new(fs)?
        })))
    }

    pub(crate) fn capacity(&self) -> usize {
        match self {
            Self::OpenCl(p) => p.capacity(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(p) => p.capacity(),
        }
    }

    pub(crate) fn batch_samples(&self) -> usize {
        match self {
            Self::OpenCl(p) => p.batch_samples(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(p) => p.batch_samples(),
        }
    }

    pub(crate) fn smoothing_capacity(&self) -> usize {
        match self {
            Self::OpenCl(p) => p.smoothing_capacity(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(p) => p.smoothing_capacity(),
        }
    }

    pub(crate) fn enable_dropouts(&mut self) -> Result<(), String> {
        match self {
            Self::OpenCl(p) => p.enable_dropouts(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(p) => p.enable_dropouts(),
        }
    }

    pub(crate) fn enable_colour_preview(
        &mut self,
        full: Option<(usize, crate::preview::RasterChroma)>,
    ) -> Result<(), String> {
        match self {
            Self::OpenCl(p) => p.enable_colour_preview(full),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(p) => p.enable_colour_preview(full),
        }
    }

    pub(crate) fn demod_rf(
        &mut self,
        raw: &Rf,
        len: usize,
        absolute: u64,
    ) -> Result<Vec<(u64, u64)>, String> {
        match self {
            Self::OpenCl(p) => p.demod_rf(raw, len, absolute),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(p) => p.demod_rf(raw, len, absolute),
        }
    }

    pub(crate) fn refine_field(
        &mut self,
        locations: &mut [f64],
        locked: &mut [bool],
    ) -> Result<RefinedField, String> {
        match self {
            Self::OpenCl(p) => p.refine_field(locations, locked),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(p) => p.refine_field(locations, locked),
        }
    }

    pub(crate) fn begin_field(
        &self,
        locations: &[f64],
        locked: &[bool],
        blank: f32,
        dropouts: Option<(u64, usize, f32)>,
    ) -> Result<FieldUpload, String> {
        match self {
            Self::OpenCl(p) => p
                .begin_field(locations, locked, blank, dropouts)
                .map(FieldUpload::OpenCl),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(p) => p
                .begin_field(locations, locked, blank, dropouts)
                .map(FieldUpload::Vulkan),
        }
    }

    pub(crate) fn finish_field(
        &self,
        upload: FieldUpload,
    ) -> Result<(Vec<u16>, Option<Intervals>), String> {
        match (self, upload) {
            (Self::OpenCl(p), FieldUpload::OpenCl(u)) => p.finish_field(u),
            #[cfg(feature = "vulkan")]
            (Self::Vulkan(p), FieldUpload::Vulkan(u)) => p.finish_field(u),
            #[cfg(feature = "vulkan")]
            _ => Err("Mismatched GPU backend field upload".into()),
        }
    }

    pub(crate) fn dropout_map(
        &self,
        locations: &[f64],
        fraction: f32,
    ) -> Result<crate::dropout::Map, String> {
        match self {
            Self::OpenCl(p) => p.dropout_map(locations, fraction),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(p) => p.dropout_map(locations, fraction),
        }
    }

    pub(crate) fn set_dropout_mask(&self, map: &crate::dropout::Map) -> Result<(), String> {
        match self {
            Self::OpenCl(p) => p.set_dropout_mask(map),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(p) => p.set_dropout_mask(map),
        }
    }

    pub(crate) fn field(
        &mut self,
        locations: &[f64],
        locked: &[bool],
        blank: f32,
    ) -> Result<Vec<u16>, String> {
        match self {
            Self::OpenCl(p) => p.field(locations, locked, blank),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(p) => p.field(locations, locked, blank),
        }
    }

    pub(crate) fn vbi(
        &mut self,
        locations: &[f64],
        locked: &[bool],
        blank: f32,
    ) -> Result<Vec<u16>, String> {
        match self {
            Self::OpenCl(p) => p.vbi(locations, locked, blank),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(p) => p.vbi(locations, locked, blank),
        }
    }

    pub(crate) fn preview(
        &mut self,
        locations: &[f64],
        locked: &[bool],
        blank: f32,
    ) -> Result<Vec<u8>, String> {
        match self {
            Self::OpenCl(p) => p.preview(locations, locked, blank),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(p) => p.preview(locations, locked, blank),
        }
    }

    pub(crate) fn preview_colour(
        &self,
        locations: &[f64],
        locked: &[bool],
        blank: f32,
    ) -> Result<Vec<u8>, String> {
        match self {
            Self::OpenCl(p) => p.preview_colour(locations, locked, blank),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(p) => p.preview_colour(locations, locked, blank),
        }
    }

    pub(crate) fn colour_pixels(&self) -> Result<Vec<u8>, String> {
        match self {
            Self::OpenCl(p) => p.colour_pixels(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(p) => p.colour_pixels(),
        }
    }

    pub(crate) fn repaired_colour_pixels(
        &self,
        map: &crate::dropout::Map,
    ) -> Result<Vec<u8>, String> {
        match self {
            Self::OpenCl(p) => p.repaired_colour_pixels(map),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(p) => p.repaired_colour_pixels(map),
        }
    }
}
