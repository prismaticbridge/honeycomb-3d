use bytemuck::Pod;
use wgpu::COPY_BUFFER_ALIGNMENT;

use crate::GpuContext;
use std::cmp::max;
use std::sync::Arc;

const INITIAL_BUFFER_SIZE: u64 = 256;

pub struct GpuBuffer {
    pub buffer: wgpu::Buffer,
    pub bytes_used: u64,
    gpu: Arc<GpuContext>,
}

impl GpuBuffer {
    pub fn new(gpu: Arc<GpuContext>, usage: wgpu::BufferUsages) -> Self {
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: INITIAL_BUFFER_SIZE,
            usage: usage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        Self {
            buffer,
            bytes_used: 0,
            gpu,
        }
    }
    fn reallocate_buffer(&mut self, target_size: u64) {
        let new_size = max(target_size, (self.buffer.size() + 1).next_power_of_two());
        let buffer_usage = self.buffer.usage();
        let new_buffer = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: new_size,
            usage: buffer_usage,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        //alignment rules yay, need to round up to 4 bytes
        encoder.copy_buffer_to_buffer(
            &self.buffer,
            0,
            &new_buffer,
            0,
            self.bytes_used.next_multiple_of(4),
        );
        let command_buffer = encoder.finish();
        self.gpu.queue.submit(std::iter::once(command_buffer));
        self.buffer = new_buffer;
        //self.gpu.queue.write_buffer(&self.buffer, 0, data);
    }
    pub fn append<T: Pod>(&mut self, data: &[T]) {
        // enforce 4-byte alignment
        debug_assert_eq!(
            size_of::<T>() % COPY_BUFFER_ALIGNMENT as usize,
            0,
            "padding required: {} is not a multiple of 4 bytes",
            std::any::type_name::<T>(),
        );
        let bytes = bytemuck::cast_slice(data);
        let end = self.bytes_used + bytes.len() as u64;
        if end > self.buffer.size() {
            self.reallocate_buffer(end);
        }
        self.gpu
            .queue
            .write_buffer(&self.buffer, self.bytes_used, bytes);
        self.bytes_used = end;
    }

    pub fn update_aligned(&mut self, offset: u32, new_data: &[u32]) {
        let data_u8: &[u8] = bytemuck::cast_slice(new_data);
        self.gpu
            .queue
            .write_buffer(&self.buffer, offset as u64, data_u8);
    }
}
