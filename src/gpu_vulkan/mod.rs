//! Batched Vulkan compute demodulation, TBC, dropout, and preview backend.
//!
//! Enabled with `--features vulkan` and selected via `--backend vulkan`.
//! Uses zero-copy unified memory on APUs (e.g. Ryzen AI 9 365, Ryzen 7 5700G)
//! and device-local buffers with staging fallback on discrete GPUs (e.g. RX 9070 XT).
mod context;
mod kernel;
mod memory;

use crate::gpu::RefinedField;
use crate::native::{
    lowpass, pal_rf_gain, pal_sync_gain, pal_video_gain, Rf, C, EDGE, HEIGHT, HOP, N, UNDER, WIDTH,
};
use ash::vk;
pub use context::devices;
use context::VulkanContext;
use kernel::{compute_barrier, push_bytes, transfer_to_compute_barrier, ComputeKernel};
use memory::GpuBuffer;
use std::sync::Arc;

const MAX_BATCH: usize = 64;
const DROPOUT_EVENTS: usize = 65536;
const DROPOUT_EVENTS_READ: usize = 4096;
const DROPOUT_CHUNK: usize = 256;

macro_rules! spv {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/spv/", $name, ".spv"))
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FftBeginPush {
    bits: u32,
    n: u32,
    inverse: i32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct FftEndPush {
    n: u32,
    inverse: i32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct StorePush {
    absolute_pos: u64,
    mask: u32,
    luma_only: i32,
    detect_dropouts: i32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct HistPush {
    start: u64,
    mask: u32,
    count: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct PulsesPush {
    start: u64,
    first_valid: u64,
    mask: u32,
    total_count: u32,
    samples_per_us: f32,
    capacity: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct RefinePush {
    mask: u32,
    rows: u32,
    samples_per_us: f32,
    threshold: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct RefineAtPush {
    mask: u32,
    rows: u32,
    samples_per_us: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct SmoothFwdPush {
    mask: u32,
    origin: u32,
    count: u32,
    b: f32,
    a: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct SmoothBwdPush {
    count: u32,
    b: f32,
    a: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct DropoutChunksPush {
    count: u32,
    fraction: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct DropoutEventsPush {
    count: u32,
    fraction: f32,
    capacity: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct TbcPush {
    mask: u32,
    blank: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VbiPush {
    mask: u32,
    lines_count: u32,
    blank: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct ExportBoundsPush {
    a: i32,
    b: i32,
}

type Intervals = Vec<(usize, usize)>;

/// Metadata for a field queued with [`Pipeline::begin_field`].
pub(crate) struct FieldUpload {
    dropouts: Option<(usize, f32)>,
}

struct DropoutGpu {
    forward: ComputeKernel,
    backward: ComputeKernel,
    median: ComputeKernel,
    chunks: ComputeKernel,
    entries: ComputeKernel,
    events: ComputeKernel,
    smoothed: GpuBuffer,
    level: GpuBuffer,
    event_list: GpuBuffer,
    event_count: GpuBuffer,
    b: f32,
    a: f32,
    _forward_out: GpuBuffer,
    _state: GpuBuffer,
    _entry: GpuBuffer,
}

struct ColourPreviewGpu {
    burst: ComputeKernel,
    pal: ComputeKernel,
    render: ComputeKernel,
    output: GpuBuffer,
    bytes: usize,
    full: Option<(usize, crate::preview::RasterChroma)>,
    _work: Vec<GpuBuffer>,
}

struct RfFormat {
    raw: GpuBuffer,
    means: ComputeKernel,
    pack: ComputeKernel,
}

pub(crate) struct Pipeline {
    ctx: Arc<VulkanContext>,
    mask: u32,
    capacity: usize,
    batch: usize,
    luma_only: bool,
    fs: f64,
    ring: GpuBuffer,
    sinc_lut: GpuBuffer,
    rf_f32: RfFormat,
    rf_u8: RfFormat,
    rf_u16: RfFormat,
    phases: GpuBuffer,
    count: GpuBuffer,
    histogram: GpuBuffer,
    slice: GpuBuffer,
    events: GpuBuffer,
    event_capacity: usize,
    origins: GpuBuffer,
    lines: GpuBuffer,
    refined: GpuBuffer,
    refined_at: GpuBuffer,
    threshold: GpuBuffer,
    output: GpuBuffer,
    demod: Vec<(ComputeKernel, u32, i32)>, // (kernel, kind, inverse): 0=fft_begin, 1=fft_end, 2=rf_bands, 3=fm_phase, 4=video_bands
    store: ComputeKernel,
    histogram_kernel: ComputeKernel,
    choose_slice: ComputeKernel,
    pulses: ComputeKernel,
    refine: ComputeKernel,
    refine_threshold: ComputeKernel,
    refine_at: ComputeKernel,
    burst: ComputeKernel,
    chroma_state: ComputeKernel,
    gain_stats: ComputeKernel,
    smooth_gain: ComputeKernel,
    tbc: ComputeKernel,
    monitor: Option<(ComputeKernel, GpuBuffer)>,
    vbi: Option<(ComputeKernel, GpuBuffer)>,
    colour_preview: Option<ColourPreviewGpu>,
    envelope: GpuBuffer,
    dropout_repair: Option<(GpuBuffer, GpuBuffer, ComputeKernel)>,
    dropout_gpu: Option<DropoutGpu>,
    _keep_alive: Vec<GpuBuffer>,
}

impl Pipeline {
    pub(crate) fn new(fs: f64) -> Result<Self, String> {
        Self::build(fs, false, false)
    }
    pub(crate) fn new_monitor(fs: f64) -> Result<Self, String> {
        Self::build(fs, true, true)
    }
    pub(crate) fn new_colour_monitor(fs: f64) -> Result<Self, String> {
        Self::build(fs, false, true)
    }

    fn build(fs: f64, luma_only: bool, monitor: bool) -> Result<Self, String> {
        let batch = std::env::var("VHS_GPU_BATCH")
            .unwrap_or_else(|_| if monitor { "32" } else { "64" }.into())
            .parse::<usize>()
            .map_err(|_| "VHS_GPU_BATCH must be an integer in 1..=64".to_string())?;
        if !(1..=MAX_BATCH).contains(&batch) {
            return Err("VHS_GPU_BATCH must be in 1..=64".into());
        }

        let ctx = VulkanContext::new()?;
        let capacity = ((fs * 0.075) as usize + batch * HOP + N).next_power_of_two();
        let mask = (capacity - 1) as u32;
        let raw_len = N + (batch - 1) * HOP;
        let event_capacity = (batch * HOP) / (fs * 3e-6).floor().max(1.0) as usize + 32;

        let ring = GpuBuffer::new(&ctx, capacity * 4 * 4, false)?;
        let means = GpuBuffer::new(&ctx, batch * 4, false)?;
        let phases = GpuBuffer::new(&ctx, batch * 2 * 4, true)?;
        let count = GpuBuffer::new(&ctx, 4, true)?;
        let histogram = GpuBuffer::new(&ctx, 128 * 4, true)?;
        let slice = GpuBuffer::new(&ctx, 4, true)?;
        let events = GpuBuffer::new(&ctx, event_capacity * 2 * 8, true)?;
        let origins = GpuBuffer::new(&ctx, (HEIGHT + 1) * 4, true)?;
        let lines = GpuBuffer::new(&ctx, (HEIGHT + 1) * 4 * 4, true)?;
        let sinc_lut = GpuBuffer::from_slice(&ctx, crate::resample::table())?;
        let refined = GpuBuffer::new(&ctx, (HEIGHT + 1) * 4 * 4, true)?;
        let refined_at = GpuBuffer::new(&ctx, (HEIGHT + 1) * 4 * 4, true)?;
        let threshold = GpuBuffer::new(&ctx, 3 * 4, true)?;
        let row_burst = GpuBuffer::new(&ctx, HEIGHT * 4 * 4, false)?;
        let output = GpuBuffer::new(&ctx, WIDTH * HEIGHT * 2 * 2, true)?;
        let pal_state = GpuBuffer::new(&ctx, 4, false)?;
        let gain_cap = GpuBuffer::new(&ctx, 4, false)?;
        let smoothed_gain = GpuBuffer::new(&ctx, HEIGHT * 4, false)?;
        let envelope = GpuBuffer::new(&ctx, 4, false)?;

        let mut tw_data = Vec::with_capacity(N);
        let mut osc_data = Vec::with_capacity(2 * N);
        let mut rf_gain_data = Vec::with_capacity(N);
        let mut chroma_gain_data = Vec::with_capacity(N);
        let mut video_gain_data = Vec::with_capacity(2 * N);
        let mut sync_gain_data = Vec::with_capacity(N);
        for k in 0..N {
            let f = k as f64 * fs / N as f64;
            if k < N / 2 {
                let w = C::polar(-std::f64::consts::TAU * k as f64 / N as f64);
                tw_data.extend([w.re, w.im]);
            }
            let rotation = C::polar(-std::f64::consts::TAU * UNDER * k as f64 / fs);
            osc_data.extend([rotation.re, rotation.im]);
            rf_gain_data.push(if k < N / 2 { pal_rf_gain(f, fs) } else { 0.0 });
            chroma_gain_data.push(if k < N / 2 {
                2.0 * (1.0 - lowpass(f, 0.15e6, 0.1e6)) * lowpass(f, 1.0e6, 0.15e6)
            } else {
                0.0
            });
            let signed = if k <= N / 2 {
                k as f64
            } else {
                k as f64 - N as f64
            };
            let gain = pal_video_gain(signed * fs / N as f64, fs);
            video_gain_data.extend([gain.re, gain.im]);
            sync_gain_data.push(pal_sync_gain(k.min(N - k) as f64 * fs / N as f64));
        }

        let tw = GpuBuffer::from_slice(&ctx, &tw_data)?;
        let oscillator = GpuBuffer::from_slice(&ctx, &osc_data)?;
        let rf_gain = GpuBuffer::from_slice(&ctx, &rf_gain_data)?;
        let chroma_gain = GpuBuffer::from_slice(&ctx, &chroma_gain_data)?;
        let video_gain = GpuBuffer::from_slice(&ctx, &video_gain_data)?;
        let sync_gain = GpuBuffer::from_slice(&ctx, &sync_gain_data)?;

        let mut work = Vec::with_capacity(12);
        for index in 0..12 {
            let elems = if luma_only && index >= 10 {
                2
            } else {
                N * batch * 2
            };
            work.push(GpuBuffer::new(&ctx, elems * 4, false)?);
        }

        let make_rf = |elem_bytes: usize, means_spv: &[u8], pack_spv: &[u8]| -> Result<RfFormat, String> {
            let raw = GpuBuffer::new(&ctx, raw_len * elem_bytes, true)?;
            let means_k = ComputeKernel::new(&ctx, means_spv, &[&raw, &means], 0)?;
            let pack_k = ComputeKernel::new(&ctx, pack_spv, &[&raw, &means, &work[0]], 0)?;
            Ok(RfFormat {
                raw,
                means: means_k,
                pack: pack_k,
            })
        };
        let rf_f32 = make_rf(4, spv!("block_means_f32"), spv!("pack_rf_f32"))?;
        let rf_u8 = make_rf(1, spv!("block_means_u8"), spv!("pack_rf_u8"))?;
        let rf_u16 = make_rf(2, spv!("block_means_u16"), spv!("pack_rf_u16"))?;

        let fft_pair = |src: &GpuBuffer, dst: &GpuBuffer, inv: i32| -> Result<Vec<(ComputeKernel, u32, i32)>, String> {
            Ok(vec![
                (
                    ComputeKernel::new(
                        &ctx,
                        spv!("fft_local_begin"),
                        &[src, dst, &tw],
                        std::mem::size_of::<FftBeginPush>() as u32,
                    )?,
                    0,
                    inv,
                ),
                (
                    ComputeKernel::new(
                        &ctx,
                        spv!("fft_local_end"),
                        &[dst, &tw],
                        std::mem::size_of::<FftEndPush>() as u32,
                    )?,
                    1,
                    inv,
                ),
            ])
        };

        let mut demod = fft_pair(&work[0], &work[1], 0)?;
        demod.push((
            ComputeKernel::new(
                &ctx,
                spv!("rf_bands"),
                &[&work[1], &rf_gain, &chroma_gain, &work[2], &work[10]],
                4,
            )?,
            2,
            0,
        ));
        demod.extend(fft_pair(&work[2], &work[3], 1)?);
        demod.push((
            ComputeKernel::new(&ctx, spv!("fm_phase"), &[&work[3], &work[4]], 4)?,
            3,
            0,
        ));
        demod.extend(fft_pair(&work[4], &work[5], 0)?);
        demod.push((
            ComputeKernel::new(
                &ctx,
                spv!("video_bands"),
                &[&work[5], &video_gain, &sync_gain, &work[6], &work[8]],
                0,
            )?,
            4,
            0,
        ));
        demod.extend(fft_pair(&work[6], &work[7], 1)?);
        demod.extend(fft_pair(&work[8], &work[9], 1)?);
        if !luma_only {
            demod.extend(fft_pair(&work[10], &work[11], 1)?);
        }

        let store = ComputeKernel::new(
            &ctx,
            spv!("store_signal"),
            &[
                &work[7],
                &work[9],
                &work[11],
                &oscillator,
                &phases,
                &ring,
                &work[3],
                &envelope,
            ],
            std::mem::size_of::<StorePush>() as u32,
        )?;
        let histogram_kernel = ComputeKernel::new(
            &ctx,
            spv!("sync_histogram"),
            &[&ring, &histogram],
            std::mem::size_of::<HistPush>() as u32,
        )?;
        let choose_slice = ComputeKernel::new(
            &ctx,
            spv!("choose_sync_slice"),
            &[&histogram, &slice],
            4,
        )?;
        let pulses = ComputeKernel::new(
            &ctx,
            spv!("find_pulses"),
            &[&ring, &count, &events, &slice],
            std::mem::size_of::<PulsesPush>() as u32,
        )?;
        let refine = ComputeKernel::new(
            &ctx,
            spv!("refine_lines"),
            &[&ring, &origins, &lines, &refined],
            std::mem::size_of::<RefinePush>() as u32,
        )?;
        let refine_threshold = ComputeKernel::new(
            &ctx,
            spv!("refine_threshold"),
            &[&refined, &threshold],
            0,
        )?;
        let refine_at = ComputeKernel::new(
            &ctx,
            spv!("refine_lines_at"),
            &[&ring, &origins, &refined, &refined_at, &threshold],
            std::mem::size_of::<RefineAtPush>() as u32,
        )?;
        let burst = ComputeKernel::new(
            &ctx,
            spv!("burst_rows"),
            &[&ring, &origins, &lines, &row_burst],
            4,
        )?;
        let chroma_state = ComputeKernel::new(
            &ctx,
            spv!("pal_chroma_state"),
            &[&row_burst, &pal_state],
            0,
        )?;
        let gain_stats = ComputeKernel::new(
            &ctx,
            spv!("burst_gain_stats"),
            &[&row_burst, &gain_cap],
            0,
        )?;
        let smooth_gain = ComputeKernel::new(
            &ctx,
            spv!("smooth_burst_gain"),
            &[&row_burst, &gain_cap, &smoothed_gain],
            0,
        )?;
        let tbc = ComputeKernel::new(
            &ctx,
            spv!("tbc_field"),
            &[
                &ring,
                &origins,
                &lines,
                &row_burst,
                &output,
                &pal_state,
                &smoothed_gain,
                &sinc_lut,
            ],
            std::mem::size_of::<TbcPush>() as u32,
        )?;

        let monitor_pair = if luma_only {
            let pixels = GpuBuffer::new(&ctx, crate::preview::WIDTH * crate::preview::HEIGHT, true)?;
            let k = ComputeKernel::new(
                &ctx,
                spv!("preview_luma"),
                &[&ring, &origins, &lines, &pixels, &sinc_lut],
                std::mem::size_of::<TbcPush>() as u32,
            )?;
            Some((k, pixels))
        } else {
            None
        };

        let mut keep_alive = work;
        keep_alive.extend([
            means,
            tw,
            oscillator,
            rf_gain,
            chroma_gain,
            video_gain,
            sync_gain,
            row_burst,
            pal_state,
            gain_cap,
            smoothed_gain,
        ]);

        eprintln!(
            "Vulkan resident pipeline: {batch} RF blocks/batch, {} MiB signal ring",
            capacity * 16 / (1 << 20)
        );

        Ok(Self {
            ctx,
            mask,
            capacity,
            batch,
            luma_only,
            fs,
            ring,
            sinc_lut,
            rf_f32,
            rf_u8,
            rf_u16,
            phases,
            count,
            histogram,
            slice,
            events,
            event_capacity,
            origins,
            lines,
            refined,
            refined_at,
            threshold,
            output,
            demod,
            store,
            histogram_kernel,
            choose_slice,
            pulses,
            refine,
            refine_threshold,
            refine_at,
            burst,
            chroma_state,
            gain_stats,
            smooth_gain,
            tbc,
            monitor: monitor_pair,
            vbi: None,
            colour_preview: None,
            envelope,
            dropout_repair: None,
            dropout_gpu: None,
            _keep_alive: keep_alive,
        })
    }

    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(crate) fn batch_samples(&self) -> usize {
        self.batch * HOP + 2 * EDGE
    }

    pub(crate) fn smoothing_capacity(&self) -> usize {
        (self.fs * 0.025) as usize
    }

    pub(crate) fn enable_dropouts(&mut self) -> Result<(), String> {
        let envelope = GpuBuffer::new(&self.ctx, self.capacity * 4, true)?;
        let mask = GpuBuffer::new(&self.ctx, WIDTH * HEIGHT, true)?;
        mask.fill_zero()?;
        let repaired = GpuBuffer::new(&self.ctx, WIDTH * HEIGHT * 2 * 2, false)?;
        let repair_kernel = ComputeKernel::new(
            &self.ctx,
            spv!("repair_dropouts"),
            &[&self.output, &mask, &repaired],
            0,
        )?;
        self.store.rebind(7, &envelope);

        let (b, a) = crate::dropout::smoothing(self.fs);
        let length = self.smoothing_capacity();
        let chunks = length.div_ceil(DROPOUT_CHUNK);
        let forward_out = GpuBuffer::new(&self.ctx, length * 4, false)?;
        let smoothed = GpuBuffer::new(&self.ctx, length * 4, true)?;
        let level = GpuBuffer::new(&self.ctx, 2 * 4, true)?;
        let state = GpuBuffer::new(&self.ctx, chunks * 4, false)?;
        let entry = GpuBuffer::new(&self.ctx, chunks * 4, false)?;
        let event_list = GpuBuffer::new(&self.ctx, DROPOUT_EVENTS * 4, true)?;
        let event_count = GpuBuffer::new(&self.ctx, 4, true)?;

        let gpu = DropoutGpu {
            forward: ComputeKernel::new(
                &self.ctx,
                spv!("smooth_forward"),
                &[&envelope, &forward_out],
                std::mem::size_of::<SmoothFwdPush>() as u32,
            )?,
            backward: ComputeKernel::new(
                &self.ctx,
                spv!("smooth_backward"),
                &[&forward_out, &smoothed],
                std::mem::size_of::<SmoothBwdPush>() as u32,
            )?,
            median: ComputeKernel::new(
                &self.ctx,
                spv!("dropout_median"),
                &[&smoothed, &level],
                4,
            )?,
            chunks: ComputeKernel::new(
                &self.ctx,
                spv!("dropout_chunks"),
                &[&smoothed, &level, &state],
                std::mem::size_of::<DropoutChunksPush>() as u32,
            )?,
            entries: ComputeKernel::new(
                &self.ctx,
                spv!("dropout_entries"),
                &[&state, &entry],
                4,
            )?,
            events: ComputeKernel::new(
                &self.ctx,
                spv!("dropout_events"),
                &[&smoothed, &level, &entry, &event_list, &event_count],
                std::mem::size_of::<DropoutEventsPush>() as u32,
            )?,
            smoothed,
            level,
            event_list,
            event_count,
            b,
            a,
            _forward_out: forward_out,
            _state: state,
            _entry: entry,
        };
        self.envelope = envelope;
        self.dropout_repair = Some((mask, repaired, repair_kernel));
        self.dropout_gpu = Some(gpu);
        Ok(())
    }

    pub(crate) fn dropout_map(
        &self,
        locations: &[f64],
        fraction: f32,
    ) -> Result<crate::dropout::Map, String> {
        let start = locations[0].floor() as u64;
        let count = (locations[HEIGHT].ceil() as u64 - start) as usize;
        if count > self.capacity || self.dropout_repair.is_none() {
            return Err("Invalid dropout envelope range".into());
        }
        let at = (start as u32 & self.mask) as usize;
        let first = count.min(self.capacity - at);
        let mut env = vec![0f32; count];
        self.envelope.read_slice(&mut env[..first], at * 4)?;
        if first < count {
            self.envelope.read_slice(&mut env[first..], 0)?;
        }
        Ok(crate::dropout::detect(
            &env, start, locations, self.fs, fraction,
        ))
    }

    pub(crate) fn set_dropout_mask(&self, map: &crate::dropout::Map) -> Result<(), String> {
        self.dropout_repair
            .as_ref()
            .ok_or("Dropout repair not configured")?
            .0
            .write_slice(&map.mask, 0)
    }

    pub(crate) fn demod_rf(
        &mut self,
        raw: &Rf,
        len: usize,
        absolute: u64,
    ) -> Result<Vec<(u64, u64)>, String> {
        let blocks = (len - 2 * EDGE) / HOP;
        let mut phases = Vec::with_capacity(blocks * 2);
        for b in 0..blocks {
            let phase = C::polar(
                (-std::f64::consts::TAU * UNDER * (absolute + b as u64 * HOP as u64) as f64
                    / self.fs)
                    .rem_euclid(std::f64::consts::TAU),
            );
            phases.extend([phase.re, phase.im]);
        }

        let rf = match raw {
            Rf::F32(v) => {
                self.rf_f32.raw.write_slice(&v[..len], 0)?;
                &self.rf_f32
            }
            Rf::U8(v) => {
                self.rf_u8.raw.write_slice(&v[..len], 0)?;
                &self.rf_u8
            }
            Rf::U16(v) => {
                self.rf_u16.raw.write_slice(&v[..len], 0)?;
                &self.rf_u16
            }
        };
        self.phases.write_slice(&phases, 0)?;
        self.count.write_slice(&[0u32], 0)?;
        self.histogram.write_slice(&[0u32; 128], 0)?;

        let blocks_u32 = blocks as u32;
        let luma_i32 = i32::from(self.luma_only);
        let phase_to_hz = (self.fs / std::f64::consts::TAU) as f32;
        let detect_dropouts = i32::from(self.dropout_gpu.is_some());
        let samples_per_us = (self.fs / 1e6) as f32;
        let total_hop = (HOP * blocks) as u32;

        // Single command buffer for the full RF demod + sync detection batch.
        self.ctx.submit_sync(|dev, cmd| {
            rf.means.dispatch(dev, cmd, [blocks_u32, 1, 1], &[]);
            compute_barrier(dev, cmd);
            rf.pack.dispatch(dev, cmd, [(N as u32).div_ceil(256), blocks_u32, 1], &[]);
            compute_barrier(dev, cmd);

            for (k, kind, inv) in &self.demod {
                match kind {
                    0 => {
                        let p = FftBeginPush {
                            bits: N.trailing_zeros(),
                            n: N as u32,
                            inverse: *inv,
                        };
                        k.dispatch(dev, cmd, [(N / 512) as u32, blocks_u32, 1], push_bytes(&p));
                    }
                    1 => {
                        let p = FftEndPush {
                            n: N as u32,
                            inverse: *inv,
                        };
                        k.dispatch(dev, cmd, [512, blocks_u32, 1], push_bytes(&p));
                    }
                    2 => {
                        k.dispatch(
                            dev,
                            cmd,
                            [(N as u32).div_ceil(256), blocks_u32, 1],
                            push_bytes(&luma_i32),
                        );
                    }
                    3 => {
                        k.dispatch(
                            dev,
                            cmd,
                            [(N as u32).div_ceil(256), blocks_u32, 1],
                            push_bytes(&phase_to_hz),
                        );
                    }
                    4 => {
                        k.dispatch(dev, cmd, [(N as u32).div_ceil(256), blocks_u32, 1], &[]);
                    }
                    _ => unreachable!(),
                }
                compute_barrier(dev, cmd);
            }

            let store_p = StorePush {
                absolute_pos: absolute,
                mask: self.mask,
                luma_only: luma_i32,
                detect_dropouts,
            };
            self.store
                .dispatch(dev, cmd, [(HOP as u32).div_ceil(256), blocks_u32, 1], push_bytes(&store_p));
            compute_barrier(dev, cmd);

            let hist_p = HistPush {
                start: absolute + EDGE as u64,
                mask: self.mask,
                count: total_hop,
            };
            self.histogram_kernel
                .dispatch(dev, cmd, [total_hop.div_ceil(256), 1, 1], push_bytes(&hist_p));
            compute_barrier(dev, cmd);

            self.choose_slice
                .dispatch(dev, cmd, [1, 1, 1], push_bytes(&total_hop));
            compute_barrier(dev, cmd);

            let pulses_p = PulsesPush {
                start: absolute + EDGE as u64,
                first_valid: EDGE as u64,
                mask: self.mask,
                total_count: total_hop,
                samples_per_us,
                capacity: self.event_capacity as u32,
            };
            self.pulses
                .dispatch(dev, cmd, [total_hop.div_ceil(256), 1, 1], push_bytes(&pulses_p));
        })?;

        if std::env::var_os("VHS_NATIVE_STATS").is_some() {
            let mut level = [0f32];
            self.slice.read_slice(&mut level, 0)?;
            eprintln!(
                "SYNC_SLICE time_s={:.4} level_hz={:.0}",
                absolute as f64 / self.fs,
                level[0]
            );
        }

        let mut count = [0u32];
        self.count.read_slice(&mut count, 0)?;
        if count[0] as usize > self.event_capacity {
            return Err("Vulkan pulse event capacity exceeded".into());
        }
        let mut raw_events = vec![0u64; count[0] as usize * 2];
        if !raw_events.is_empty() {
            self.events.read_slice(&mut raw_events, 0)?;
        }
        let mut result: Vec<_> = raw_events
            .as_chunks::<2>()
            .0
            .iter()
            .map(|e| (e[0], e[1]))
            .collect();
        result.sort_unstable_by_key(|e| e.0);
        Ok(result)
    }

    pub(crate) fn refine_field(
        &mut self,
        locations: &mut [f64],
        locked: &mut [bool],
    ) -> Result<RefinedField, String> {
        let rows = locations.len() as u32;
        let origins: Vec<u32> = locations
            .iter()
            .map(|p| (*p as u64 as u32) & self.mask)
            .collect();
        let lines: Vec<f32> = locations
            .iter()
            .zip(locked.iter())
            .flat_map(|(p, &ok)| [p.fract() as f32, 0.0, if ok { 1.0 } else { 0.0 }, 0.0])
            .collect();
        self.origins.write_slice(&origins, 0)?;
        self.lines.write_slice(&lines, 0)?;

        let samples_per_us = (self.fs / 1e6) as f32;
        let refine_p = RefinePush {
            mask: self.mask,
            rows,
            samples_per_us,
            threshold: 0.0,
        };
        let refine_at_p = RefineAtPush {
            mask: self.mask,
            rows,
            samples_per_us,
        };
        let groups = rows.div_ceil(64);
        self.ctx.submit_sync(|dev, cmd| {
            self.refine
                .dispatch(dev, cmd, [groups, 1, 1], push_bytes(&refine_p));
            compute_barrier(dev, cmd);
            self.refine_threshold.dispatch(dev, cmd, [1, 1, 1], &[]);
            compute_barrier(dev, cmd);
            self.refine_at
                .dispatch(dev, cmd, [groups, 1, 1], push_bytes(&refine_at_p));
        })?;

        let mut first = vec![0f32; locations.len() * 4];
        let mut second = vec![0f32; locations.len() * 4];
        let mut threshold = [0f32; 3];
        self.refined.read_slice(&mut first, 0)?;
        self.threshold.read_slice(&mut threshold, 0)?;
        self.refined_at.read_slice(&mut second, 0)?;

        let apply = |locations: &mut [f64], locked: &mut [bool], result: &[f32]| {
            for ((p, valid), row) in locations
                .iter_mut()
                .zip(locked.iter_mut())
                .zip(result.as_chunks::<4>().0)
            {
                *p = p.floor() + row[0] as f64;
                *valid &= row[3] > 0.0;
            }
        };
        apply(locations, locked, &first);
        let levels = first
            .as_chunks::<4>()
            .0
            .iter()
            .zip(locked.iter())
            .map(|(v, &ok)| ok.then_some((v[1], v[2])))
            .collect();
        if threshold[2] > 100.0 {
            apply(locations, locked, &second);
        }
        Ok(RefinedField { levels })
    }

    pub(crate) fn begin_field(
        &self,
        locations: &[f64],
        locked: &[bool],
        blank: f32,
        dropouts: Option<(u64, usize, f32)>,
    ) -> Result<FieldUpload, String> {
        let (origins, lines) = self.field_lines(locations, locked);
        self.origins.write_slice(&origins, 0)?;
        self.lines.write_slice(&lines, 0)?;

        let tbc_p = TbcPush {
            mask: self.mask,
            blank,
        };
        self.ctx.submit_sync(|dev, cmd| {
            if let (Some((start, count, fraction)), Some(gpu)) = (dropouts, &self.dropout_gpu) {
                if count > 0 && count <= self.smoothing_capacity() {
                    let count_u32 = count as u32;
                    let chunks = count.div_ceil(DROPOUT_CHUNK) as u32;
                    let chunk_groups = chunks.div_ceil(64);
                    unsafe { dev.cmd_fill_buffer(cmd, gpu.event_count.raw, 0, 4, 0) };
                    transfer_to_compute_barrier(dev, cmd);

                    let fwd = SmoothFwdPush {
                        mask: self.mask,
                        origin: start as u32 & self.mask,
                        count: count_u32,
                        b: gpu.b,
                        a: gpu.a,
                    };
                    gpu.forward
                        .dispatch(dev, cmd, [chunk_groups, 1, 1], push_bytes(&fwd));
                    compute_barrier(dev, cmd);

                    let bwd = SmoothBwdPush {
                        count: count_u32,
                        b: gpu.b,
                        a: gpu.a,
                    };
                    gpu.backward
                        .dispatch(dev, cmd, [chunk_groups, 1, 1], push_bytes(&bwd));
                    compute_barrier(dev, cmd);

                    gpu.median
                        .dispatch(dev, cmd, [1, 1, 1], push_bytes(&count_u32));
                    compute_barrier(dev, cmd);

                    let ch_p = DropoutChunksPush {
                        count: count_u32,
                        fraction,
                    };
                    gpu.chunks
                        .dispatch(dev, cmd, [chunk_groups, 1, 1], push_bytes(&ch_p));
                    compute_barrier(dev, cmd);

                    gpu.entries
                        .dispatch(dev, cmd, [1, 1, 1], push_bytes(&chunks));
                    compute_barrier(dev, cmd);

                    let ev_p = DropoutEventsPush {
                        count: count_u32,
                        fraction,
                        capacity: DROPOUT_EVENTS as u32,
                    };
                    gpu.events
                        .dispatch(dev, cmd, [chunk_groups, 1, 1], push_bytes(&ev_p));
                    compute_barrier(dev, cmd);
                }
            }
            self.record_tbc(dev, cmd, &tbc_p);
        })?;

        Ok(FieldUpload {
            dropouts: dropouts.map(|d| (d.1, d.2)),
        })
    }

    pub(crate) fn finish_field(
        &self,
        upload: FieldUpload,
    ) -> Result<(Vec<u16>, Option<Intervals>), String> {
        let mut pixels = vec![0u16; WIDTH * HEIGHT * 2];
        self.output.read_slice(&mut pixels, 0)?;

        let (Some((count, fraction)), Some(gpu)) = (upload.dropouts, &self.dropout_gpu) else {
            return Ok((pixels, None));
        };
        let mut level = [0f32; 2];
        let mut total = [0u32];
        let mut events = vec![0u32; DROPOUT_EVENTS_READ];
        gpu.level.read_slice(&mut level, 0)?;
        gpu.event_count.read_slice(&mut total, 0)?;
        gpu.event_list.read_slice(&mut events, 0)?;

        let total = total[0] as usize;
        if level[1] < 32.0 {
            return Ok((pixels, Some(Vec::new())));
        }
        if total > DROPOUT_EVENTS {
            let mut smoothed = vec![0f32; count];
            gpu.smoothed.read_slice(&mut smoothed, 0)?;
            return Ok((
                pixels,
                Some(crate::dropout::raw_intervals(&smoothed, fraction)),
            ));
        }
        if total > DROPOUT_EVENTS_READ {
            events.resize(total, 0);
            gpu.event_list
                .read_slice(&mut events[DROPOUT_EVENTS_READ..], DROPOUT_EVENTS_READ * 4)?;
        }
        events.truncate(total);
        Ok((
            pixels,
            Some(crate::dropout::event_intervals(&mut events, count)),
        ))
    }

    pub(crate) fn repaired_colour_pixels(
        &self,
        map: &crate::dropout::Map,
    ) -> Result<Vec<u8>, String> {
        let (mask, _, _) = self
            .dropout_repair
            .as_ref()
            .ok_or("Dropout repair not configured")?;
        mask.write_slice(&map.mask, 0)?;
        self.correct_tbc()?;
        self.colour_pixels()
    }

    pub(crate) fn field(
        &mut self,
        locations: &[f64],
        locked: &[bool],
        blank: f32,
    ) -> Result<Vec<u16>, String> {
        self.render_tbc(locations, locked, blank)?;
        let mut pixels = vec![0u16; WIDTH * HEIGHT * 2];
        self.output.read_slice(&mut pixels, 0)?;
        Ok(pixels)
    }

    pub(crate) fn vbi(
        &mut self,
        locations: &[f64],
        locked: &[bool],
        blank: f32,
    ) -> Result<Vec<u16>, String> {
        let (origins, lines) = self.field_lines(locations, locked);
        self.origins.write_slice(&origins, 0)?;
        self.lines.write_slice(&lines, 0)?;
        if self.vbi.is_none() {
            let output = GpuBuffer::new(&self.ctx, crate::vbi::WIDTH * crate::vbi::LINES * 2, true)?;
            let kernel = ComputeKernel::new(
                &self.ctx,
                spv!("vbi_luma"),
                &[&self.ring, &self.origins, &self.lines, &output, &self.sinc_lut],
                std::mem::size_of::<VbiPush>() as u32,
            )?;
            self.vbi = Some((kernel, output));
        }
        let (kernel, output) = self.vbi.as_ref().unwrap();
        let push = VbiPush {
            mask: self.mask,
            lines_count: crate::vbi::LINES as u32,
            blank,
        };
        let gx = (crate::vbi::WIDTH as u32).div_ceil(16);
        let gy = (crate::vbi::LINES as u32).div_ceil(16);
        self.ctx.submit_sync(|dev, cmd| {
            kernel.dispatch(dev, cmd, [gx, gy, 1], push_bytes(&push));
        })?;
        let mut pixels = vec![0u16; crate::vbi::WIDTH * crate::vbi::LINES];
        output.read_slice(&mut pixels, 0)?;
        Ok(pixels)
    }

    pub(crate) fn enable_colour_preview(
        &mut self,
        full: Option<(usize, crate::preview::RasterChroma)>,
    ) -> Result<(), String> {
        let bytes = match full {
            Some((width, _)) => width * crate::preview::FULL_HEIGHT * 3 / 2,
            None => crate::preview::WIDTH * 288 * 3 / 2,
        };
        let whole = matches!(full, Some((_, crate::preview::RasterChroma::Whole)));
        let burst_buf = GpuBuffer::new(&self.ctx, HEIGHT * 3 * 4, false)?;
        let component = GpuBuffer::new(&self.ctx, WIDTH * HEIGHT * 3 * 4, false)?;
        let coeff = GpuBuffer::from_slice(&self.ctx, &crate::export::coefficients())?;
        let output = GpuBuffer::new(&self.ctx, bytes, true)?;

        let burst = ComputeKernel::new(
            &self.ctx,
            spv!("export_burst"),
            &[&self.output, &burst_buf],
            std::mem::size_of::<ExportBoundsPush>() as u32,
        )?;
        let pal = if whole {
            ComputeKernel::new(
                &self.ctx,
                spv!("export_pal_full"),
                &[&self.output, &burst_buf, &coeff, &component],
                0,
            )?
        } else {
            ComputeKernel::new(
                &self.ctx,
                spv!("export_pal"),
                &[&self.output, &burst_buf, &coeff, &component],
                std::mem::size_of::<ExportBoundsPush>() as u32,
            )?
        };
        let render = if full.is_some() {
            ComputeKernel::new(
                &self.ctx,
                spv!("preview_full_nv12"),
                &[&self.output, &component, &output],
                std::mem::size_of::<ExportBoundsPush>() as u32,
            )?
        } else {
            ComputeKernel::new(
                &self.ctx,
                spv!("preview_colour_nv12"),
                &[&component, &output],
                0,
            )?
        };
        self.colour_preview = Some(ColourPreviewGpu {
            burst,
            pal,
            render,
            output,
            bytes,
            full,
            _work: vec![burst_buf, component, coeff],
        });
        Ok(())
    }

    pub(crate) fn preview_colour(
        &self,
        locations: &[f64],
        locked: &[bool],
        blank: f32,
    ) -> Result<Vec<u8>, String> {
        self.render_tbc(locations, locked, blank)?;
        self.colour_pixels()
    }

    pub(crate) fn colour_pixels(&self) -> Result<Vec<u8>, String> {
        let p = self
            .colour_preview
            .as_ref()
            .ok_or("Colour preview pipeline is not configured")?;
        let burst_p = ExportBoundsPush { a: 98, b: 138 };
        let pal_p = ExportBoundsPush { a: 185, b: 1107 };
        self.ctx.submit_sync(|dev, cmd| {
            p.burst
                .dispatch(dev, cmd, [(HEIGHT as u32).div_ceil(64), 1, 1], push_bytes(&burst_p));
            compute_barrier(dev, cmd);
            match p.full {
                Some((_, crate::preview::RasterChroma::Whole)) => {
                    p.pal.dispatch(
                        dev,
                        cmd,
                        [(WIDTH as u32).div_ceil(16), (HEIGHT as u32).div_ceil(16), 1],
                        &[],
                    );
                }
                _ => {
                    p.pal.dispatch(
                        dev,
                        cmd,
                        [922u32.div_ceil(16), 288u32.div_ceil(16), 1],
                        push_bytes(&pal_p),
                    );
                }
            }
            compute_barrier(dev, cmd);
            match p.full {
                Some((width, mode)) => {
                    let render_p = ExportBoundsPush {
                        a: width as i32,
                        b: mode.code(),
                    };
                    p.render.dispatch(
                        dev,
                        cmd,
                        [
                            (width as u32).div_ceil(16),
                            (crate::preview::FULL_HEIGHT as u32).div_ceil(16),
                            1,
                        ],
                        push_bytes(&render_p),
                    );
                }
                None => {
                    p.render.dispatch(
                        dev,
                        cmd,
                        [720u32.div_ceil(16), 288u32.div_ceil(16), 1],
                        &[],
                    );
                }
            }
        })?;
        let mut out = vec![0u8; p.bytes];
        p.output.read_slice(&mut out, 0)?;
        Ok(out)
    }

    pub(crate) fn preview(
        &mut self,
        locations: &[f64],
        locked: &[bool],
        blank: f32,
    ) -> Result<Vec<u8>, String> {
        let (origins, lines) = self.field_lines(locations, locked);
        self.origins.write_slice(&origins, 0)?;
        self.lines.write_slice(&lines, 0)?;
        let (kernel, output) = self
            .monitor
            .as_ref()
            .ok_or("Preview pipeline is not configured")?;
        let push = TbcPush {
            mask: self.mask,
            blank,
        };
        let gx = (crate::preview::WIDTH as u32).div_ceil(16);
        let gy = (crate::preview::HEIGHT as u32).div_ceil(16);
        self.ctx.submit_sync(|dev, cmd| {
            kernel.dispatch(dev, cmd, [gx, gy, 1], push_bytes(&push));
        })?;
        let mut pixels = vec![0u8; crate::preview::WIDTH * crate::preview::HEIGHT];
        output.read_slice(&mut pixels, 0)?;
        Ok(pixels)
    }

    fn render_tbc(&self, locations: &[f64], locked: &[bool], blank: f32) -> Result<(), String> {
        let (origins, lines) = self.field_lines(locations, locked);
        self.origins.write_slice(&origins, 0)?;
        self.lines.write_slice(&lines, 0)?;
        let push = TbcPush {
            mask: self.mask,
            blank,
        };
        self.ctx.submit_sync(|dev, cmd| {
            self.record_tbc(dev, cmd, &push);
        })?;
        self.correct_tbc()
    }

    fn record_tbc(&self, dev: &ash::Device, cmd: vk::CommandBuffer, push: &TbcPush) {
        self.burst
            .dispatch(dev, cmd, [(HEIGHT as u32).div_ceil(64), 1, 1], push_bytes(&self.mask));
        compute_barrier(dev, cmd);
        self.chroma_state.dispatch(dev, cmd, [1, 1, 1], &[]);
        compute_barrier(dev, cmd);
        self.gain_stats.dispatch(dev, cmd, [1, 1, 1], &[]);
        compute_barrier(dev, cmd);
        self.smooth_gain
            .dispatch(dev, cmd, [(HEIGHT as u32).div_ceil(64), 1, 1], &[]);
        compute_barrier(dev, cmd);
        self.tbc.dispatch(
            dev,
            cmd,
            [((WIDTH * HEIGHT) as u32).div_ceil(256), 1, 1],
            push_bytes(push),
        );
    }

    fn correct_tbc(&self) -> Result<(), String> {
        if let Some((_, repaired, kernel)) = &self.dropout_repair {
            self.ctx.submit_sync(|dev, cmd| {
                kernel.dispatch(
                    dev,
                    cmd,
                    [((WIDTH * HEIGHT * 2) as u32).div_ceil(256), 1, 1],
                    &[],
                );
            })?;
            self.output.copy_from(repaired, WIDTH * HEIGHT * 2 * 2)?;
        }
        Ok(())
    }

    fn field_lines(&self, locations: &[f64], locked: &[bool]) -> (Vec<u32>, Vec<f32>) {
        let origins: Vec<_> = locations
            .iter()
            .map(|p| (*p as u64 as u32) & self.mask)
            .collect();
        let lines: Vec<_> = locations
            .iter()
            .enumerate()
            .flat_map(|(i, p)| {
                [
                    p.fract() as f32,
                    if i < HEIGHT {
                        ((locations[i + 1] - p) / WIDTH as f64) as f32
                    } else {
                        0.0
                    },
                    if locked[i] { 1.0 } else { 0.0 },
                    0.0,
                ]
            })
            .collect();
        (origins, lines)
    }
}
