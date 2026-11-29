use crate::material::Material;
use std::sync::Arc;

use wgpu::BindGroupLayout;

use crate::GpuContext;

pub struct Scene {
    pub materials: Vec<Material>,
    sampler: wgpu::Sampler,

    gpu: Arc<GpuContext>,
}

impl Scene {
    pub(crate) fn new(gpu: Arc<GpuContext>) -> Self {
        let diffuse_sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
            label: None,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        Self {
            materials: Vec::new(),
            sampler: diffuse_sampler,
            gpu,
        }
    }

    pub fn add_material(&mut self, image_path: &str, bind_group_layout: &BindGroupLayout) -> usize {
        let maybe_material = Material::new(image_path, &self.gpu, bind_group_layout, &self.sampler);
        let material = match maybe_material {
            Ok(material) => material,
            Err(e) => {
                eprintln!("Error: failed to load material: {}", e);
                return 0;
            }
        };
        self.materials.push(material);
        self.materials.len() - 1
    }

    pub fn add_solid_material(&mut self, bind_group_layout: &BindGroupLayout) -> usize {
        self.materials
            .push(Material::solid(&self.gpu, bind_group_layout, &self.sampler));
        self.materials.len() - 1
    }

    pub fn render_materials(&self, render_pass: &mut wgpu::RenderPass) {
        for material in &self.materials {
            material.render(render_pass);
        }
    }
}
