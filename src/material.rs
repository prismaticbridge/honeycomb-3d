use crate::vertex::{InterpolatedPose, Transform, Vertex};
use glam::{Mat4, Vec3};
use image;
use std::sync::Arc;

use crate::{GpuContext, buffer::GpuBuffer};

pub struct Mesh {
    pub vertex_offset: u32,
    pub index_offset: u32,
    pub num_indices: u32,
    pub transformations: Vec<Mat4>, //each instance gets one transformation
    pub interpolated_poses: Vec<InterpolatedPose>,
    pub interpolated_transforms: Vec<Mat4>, //basically a temporary buffer
    pub direct_transform_buffer: GpuBuffer,
    pub interpolated_transform_buffer: GpuBuffer,
    external_buffers: Option<ExternalMeshBuffers>,
}

struct ExternalMeshBuffers {
    vertex: wgpu::Buffer,
    index: wgpu::Buffer,
}

impl Mesh {
    fn new(
        gpu: &Arc<GpuContext>,
        vertex_offset: u32,
        index_offset: u32,
        num_indices: u32,
        external_buffers: Option<ExternalMeshBuffers>,
    ) -> Self {
        Self {
            vertex_offset,
            index_offset,
            num_indices,
            transformations: Vec::new(),
            interpolated_poses: Vec::new(),
            interpolated_transforms: Vec::new(),
            direct_transform_buffer: GpuBuffer::new(gpu.clone(), wgpu::BufferUsages::VERTEX),
            interpolated_transform_buffer: GpuBuffer::new(gpu.clone(), wgpu::BufferUsages::VERTEX),
            external_buffers,
        }
    }
}

pub struct Material {
    gpu: Arc<GpuContext>,
    pub bind_group: wgpu::BindGroup,
    //not needed now, but maybe later to support loading/unloading materials
    pub _texture: wgpu::Texture,
    pub _view: wgpu::TextureView,

    pub meshes: Vec<Mesh>,
    vertex_buffer: GpuBuffer,
    index_buffer: GpuBuffer,
}

impl Material {
    pub(crate) fn new(
        image_path: &str,
        gpu: &Arc<GpuContext>,
        bind_group_layout: &wgpu::BindGroupLayout,
        diffuse_sampler: &wgpu::Sampler,
    ) -> Result<Material, image::ImageError> {
        let rgb_image = image::ImageReader::open(image_path)?.decode()?.to_rgba8();
        let dimensions = rgb_image.dimensions();
        Ok(Self::from_rgba(
            gpu,
            bind_group_layout,
            diffuse_sampler,
            image_path,
            rgb_image.as_raw(),
            dimensions.0,
            dimensions.1,
        ))
    }

    /// Solid color with no texture, implemented as 1x1 white texture multipled by vertex colors
    pub(crate) fn solid(
        gpu: &Arc<GpuContext>,
        bind_group_layout: &wgpu::BindGroupLayout,
        diffuse_sampler: &wgpu::Sampler,
    ) -> Material {
        Self::from_rgba(
            gpu,
            bind_group_layout,
            diffuse_sampler,
            "solid material",
            &[255, 255, 255, 255],
            1,
            1,
        )
    }

    fn from_rgba(
        gpu: &Arc<GpuContext>,
        bind_group_layout: &wgpu::BindGroupLayout,
        diffuse_sampler: &wgpu::Sampler,
        label: &str,
        data: &[u8],
        width: u32,
        height: u32,
    ) -> Material {
        let texture_size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let diffuse_texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: texture_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfoBase {
                texture: &diffuse_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * width),
                rows_per_image: Some(4 * height),
            },
            texture_size,
        );

        let diffuse_texture_view =
            diffuse_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let diffuse_bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&diffuse_texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(diffuse_sampler),
                },
            ],
        });

        Self {
            gpu: gpu.clone(),
            bind_group: diffuse_bind_group,
            _texture: diffuse_texture,
            _view: diffuse_texture_view,

            meshes: Vec::new(),
            vertex_buffer: GpuBuffer::new(gpu.clone(), wgpu::BufferUsages::VERTEX),
            index_buffer: GpuBuffer::new(gpu.clone(), wgpu::BufferUsages::INDEX),
        }
    }

    pub fn create_mesh(&mut self, mesh: &[Vertex], indices: &[u32]) -> usize {
        let new_mesh = Mesh::new(
            &self.gpu,
            self.vertex_buffer.bytes_used as u32 / size_of::<Vertex>() as u32,
            self.index_buffer.bytes_used as u32 / size_of::<u32>() as u32,
            indices.len() as u32,
            None,
        );
        self.vertex_buffer.append(mesh);
        self.index_buffer.append(indices);
        self.meshes.push(new_mesh);
        self.meshes.len() - 1
    }

    /// Creates a mesh from caller-provided vertex and index buffers instead of
    /// copying vertex/index data into the material's internal buffers.
    ///
    /// The buffers use `Vertex` layout and `u32` indices. The mesh
    /// covers indices `index_offset..index_offset + num_indices` and passes
    /// `base_vertex` as the draw call's base vertex, so one buffer pair can hold
    /// multiple meshes.
    pub fn create_mesh_from_buffers(
        &mut self,
        vertex_buffer: wgpu::Buffer,
        index_buffer: wgpu::Buffer,
        index_offset: u32,
        num_indices: u32,
        base_vertex: u32,
    ) -> usize {
        debug_assert!(
            vertex_buffer.usage().contains(wgpu::BufferUsages::VERTEX),
            "external vertex buffer must have VERTEX usage"
        );
        debug_assert!(
            index_buffer.usage().contains(wgpu::BufferUsages::INDEX),
            "external index buffer must have INDEX usage"
        );

        let new_mesh = Mesh::new(
            &self.gpu,
            base_vertex,
            index_offset,
            num_indices,
            Some(ExternalMeshBuffers {
                vertex: vertex_buffer,
                index: index_buffer,
            }),
        );
        self.meshes.push(new_mesh);
        self.meshes.len() - 1
    }

    pub fn add_instance(&mut self, transform: glam::Mat4, mesh: usize) {
        let mesh = &mut self.meshes[mesh];
        let size = mesh.transformations.len();
        mesh.transformations.push(transform);
        mesh.direct_transform_buffer
            .append(&mesh.transformations[size..size + 1]);
    }

    pub fn add_interpolated_instance(&mut self, transform: &Transform, mesh: usize) {
        let mesh = &mut self.meshes[mesh];
        let interpolated_pose = InterpolatedPose::new(transform.clone());
        mesh.interpolated_poses.push(interpolated_pose);
        mesh.interpolated_transforms.push(Mat4::IDENTITY);
        let len = mesh.interpolated_transforms.len();
        mesh.interpolated_transform_buffer
            .append(&mesh.interpolated_transforms[len - 1..len]);
    }

    pub fn move_object_world(&mut self, mesh: usize, object: usize, position: Vec3) {
        let mesh = &mut self.meshes[mesh];
        let translation_matrix = Mat4::from_translation(position);
        mesh.transformations[object] = translation_matrix * mesh.transformations[object];
        mesh.direct_transform_buffer.update_aligned(
            (object * size_of::<Mat4>()) as u32,
            bytemuck::cast_slice(&[mesh.transformations[object]]),
        );
    }

    pub fn update_interpolations(&mut self, frame_timestamp: u64) {
        for mesh in &mut self.meshes {
            for i in 0..mesh.interpolated_poses.len() {
                let transform = mesh.interpolated_poses[i].interpolate(frame_timestamp);
                mesh.interpolated_transforms[i] = transform;
            }
            // only write if something got updated
            if !mesh.interpolated_transforms.is_empty() {
                mesh.interpolated_transform_buffer
                    .update_aligned(0, bytemuck::cast_slice(&mesh.interpolated_transforms));
            }
        }
    }

    pub fn render(&self, render_pass: &mut wgpu::RenderPass) {
        render_pass.set_bind_group(1, Some(&self.bind_group), &[]);

        let mut last_bound_vb: Option<&wgpu::Buffer> = None;
        let mut last_bound_ib: Option<&wgpu::Buffer> = None;
        for mesh in &self.meshes {
            let (vb, ib) = match &mesh.external_buffers {
                Some(buffers) => (&buffers.vertex, &buffers.index),
                None => (&self.vertex_buffer.buffer, &self.index_buffer.buffer),
            };

            if last_bound_vb != Some(vb) {
                render_pass.set_vertex_buffer(0, vb.slice(..));
                last_bound_vb = Some(vb);
            }
            if last_bound_ib != Some(ib) {
                render_pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                last_bound_ib = Some(ib);
            }
            render_pass.set_vertex_buffer(1, mesh.direct_transform_buffer.buffer.slice(..));
            render_pass.draw_indexed(
                mesh.index_offset..(mesh.index_offset + mesh.num_indices),
                mesh.vertex_offset as i32,
                0..mesh.transformations.len() as u32,
            );
            render_pass.set_vertex_buffer(1, mesh.interpolated_transform_buffer.buffer.slice(..));
            render_pass.draw_indexed(
                mesh.index_offset..(mesh.index_offset + mesh.num_indices),
                mesh.vertex_offset as i32,
                0..mesh.interpolated_transforms.len() as u32,
            );
        }
    }
}
