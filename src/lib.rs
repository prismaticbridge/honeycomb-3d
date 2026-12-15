use crate::{
    buffer::GpuBuffer,
    constants::{FAR_DISTANCE, FOV_AREA, NEAR_DISTANCE},
    scene::Scene,
    utils::{SurfaceError, try_create_surface},
    vertex::{InterpolatedPose, TRANSFORM_MATRIX_DESC, Transform, Vertex},
};
use glam::{Mat4, Quat, Vec3, Vec4};
use std::{num::NonZeroU64, sync::Arc, time::Instant};
use std::{path::PathBuf, sync::Mutex};
use wgpu::{Features, util::DeviceExt, wgt::QueueDescriptor};
use winit::{
    event_loop::{ActiveEventLoop, EventLoop},
    window::Window,
};

pub mod buffer;
pub mod constants;
mod material;
mod scene;
mod skybox;
pub mod utils;
pub mod vertex;

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

// Needed to unproject points for the skybox
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CameraUniform {
    view_proj: Mat4,
    inv_view: Mat4,
    ray_scale: [f32; 4],
}

/// Camera-space direction for an NDC coordinate is:
/// (ndc.x * ray_scale.x, ndc.y * ray_scale.y, ray_scale.z)
fn skybox_ray_scale(projection_matrix: &Mat4) -> [f32; 4] {
    let inverse_projection = projection_matrix.inverse();
    let unproject = |x: f32, y: f32| {
        let point = inverse_projection * Vec4::new(x, y, 0.0, 1.0);
        point.truncate() / point.w
    };

    let center = unproject(0.0, 0.0);
    let right = unproject(1.0, 0.0);
    let up = unproject(0.0, 1.0);

    [right.x - center.x, up.y - center.y, center.z, 0.0]
}

pub fn create_event_loop() -> EventLoop<()> {
    EventLoop::new().unwrap()
}

pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

pub struct Renderer {
    ///Window isn't used in renderer, the application should hold a separate Arc clone
    pub window: Arc<Window>,
    gpu: Arc<GpuContext>,
    pub enabled_features: wgpu::Features,

    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    is_surface_configured: Mutex<bool>, // so render() doesn't require mutable reference and can be run asynchronously

    render_pipeline: wgpu::RenderPipeline,
    skybox_pipeline: wgpu::RenderPipeline,
    skybox: Option<skybox::Skybox>,

    texture_bind_group_layout: wgpu::BindGroupLayout,

    view_pose: InterpolatedPose,
    view_matrix: Mat4,
    projection_matrix: Mat4,
    //not really worth storing view_proj, since it changes basically every frame
    // view_proj_matrix: Mat4,
    //uniform buffers currently only used for camera
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    additional_buffers: Arc<Mutex<Vec<GpuBuffer>>>,
    additional_buffer_slots: Vec<u32>,
    additional_bg_layouts: Vec<wgpu::BindGroupLayout>,
    additional_bg: Vec<wgpu::BindGroup>,

    depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,

    scenes: Vec<Scene>,
    active_scene: Option<usize>,

    asset_root: PathBuf,

    timestamp_start: Instant,
    frame_timestamp_us: u64, // for interpolations between updates
}

pub struct ShaderConfig<'a> {
    /// Path to a custom WGSL shader using the unified vertex layout.
    pub shader_path: PathBuf,
    /// Extra bind group layouts. They are bound starting at group 2.
    pub additional_bind_group_layouts: &'a [wgpu::BindGroupLayoutDescriptor<'a>],
}

// this is needed multiple times
fn create_depth_texture(
    width: u32,
    height: u32,
    device: &wgpu::Device,
) -> (wgpu::Texture, wgpu::TextureView) {
    let depth_size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let depth_desc = wgpu::TextureDescriptor {
        label: Some("depth texture"),
        size: depth_size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        view_formats: &[DEPTH_FORMAT],
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        texture_binding_view_dimension: None,
    };
    let depth_texture = device.create_texture(&depth_desc);
    let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
    (depth_texture, depth_view)
}

impl Renderer {
    pub async fn new<'a>(
        event_loop: &ActiveEventLoop,
        gpu_features: &wgpu::Features,
        shader_config: Option<&ShaderConfig<'a>>,
    ) -> Result<Self, Features> {
        //Window creation
        let window_attributes = Window::default_attributes();
        let window = Arc::new(event_loop.create_window(window_attributes).unwrap());
        window.set_visible(true);
        window.request_redraw();

        //Instance
        let size = window.inner_size();
        let window_width = size.width;
        let window_height = size.height;

        let (instance, surface) = try_create_surface(window.clone());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::from_env()
                    .unwrap_or(wgpu::PowerPreference::LowPower),
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .unwrap();

        let supported_features = adapter.features();
        if !supported_features.contains(*gpu_features) {
            return Err(supported_features);
        }

        //Device and queue creation
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: None,
                required_features: *gpu_features,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                required_limits: wgpu::Limits::default(),
                memory_hints: Default::default(),
                trace: wgpu::Trace::Off,
                default_queue: QueueDescriptor::default(),
            })
            .await
            .unwrap();

        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps
            .formats
            .iter()
            .find(|f| f.has_srgb_suffix())
            .copied()
            .unwrap_or(surface_caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width,
            height: size.height,
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
            color_space: wgpu::SurfaceColorSpace::Auto,
        };

        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        //Shared states between render pipelines
        let primitive_state = wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            // cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        };
        let multisample_state = wgpu::MultisampleState {
            count: 1,
            mask: !0,
            alpha_to_coverage_enabled: false,
        };
        let depth_stencil = wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        };
        let texture_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("texture bind group layout"),
                //Slot 0 is texture, slot 1 is sampler
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        let skybox_shader =
            device.create_shader_module(wgpu::include_wgsl!("../shaders/skybox.wgsl"));
        let skybox_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("skybox pipeline layout"),
                bind_group_layouts: &[
                    Some(&uniform_bind_group_layout),
                    Some(&texture_bind_group_layout),
                ],
                immediate_size: 0,
            });
        let skybox_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("skybox pipeline"),
            layout: Some(&skybox_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &skybox_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &skybox_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: None,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: multisample_state.clone(),
            multiview_mask: None,
            cache: None,
        });

        let shader = device.create_shader_module(match shader_config {
            None => wgpu::include_wgsl!("../shaders/mesh.wgsl"),
            Some(config) => {
                let shader_src = std::fs::read_to_string(&config.shader_path)
                    .expect(&format!("Failed to read {}", config.shader_path.display()));
                wgpu::ShaderModuleDescriptor {
                    label: None,
                    source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(shader_src)),
                }
            }
        });
        // User-provided bind group layouts are bound starting at group 2.
        let additional_bg_layouts: Vec<wgpu::BindGroupLayout> = match shader_config {
            Some(config) => config
                .additional_bind_group_layouts
                .iter()
                .map(|desc| device.create_bind_group_layout(desc))
                .collect(),
            None => Vec::new(),
        };

        let view_pose_transform = Transform::new(); //scale is always (1, 1, 1)
        let view_pose = InterpolatedPose::new(view_pose_transform);
        let view_matrix = view_pose.interpolate(0); //returns identity

        let aspect_ratio = window_width as f32 / window_height as f32;
        let vfov = (FOV_AREA / aspect_ratio).sqrt().to_radians();
        let projection_matrix = glam::camera::rh::proj::directx::perspective(
            vfov,
            aspect_ratio,
            NEAR_DISTANCE,
            FAR_DISTANCE,
        );

        let view_proj_matrix = projection_matrix * view_matrix;
        let camera_uniform = CameraUniform {
            view_proj: view_proj_matrix,
            inv_view: view_matrix.inverse(),
            ray_scale: skybox_ray_scale(&projection_matrix),
        };

        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("uniform buffer init descriptor"),
            contents: bytemuck::cast_slice(&[camera_uniform]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("uniform bind group"),
            layout: &uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniform_buffer,
                    offset: 0,
                    size: NonZeroU64::new(size_of::<CameraUniform>() as u64),
                }),
            }],
        });

        let (depth_texture, depth_view) =
            create_depth_texture(window_width, window_height, &device);

        // let depth_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        //     address_mode_u: wgpu::AddressMode::ClampToEdge,
        //     address_mode_v: wgpu::AddressMode::ClampToEdge,
        //     address_mode_w: wgpu::AddressMode::ClampToEdge,
        //     mag_filter: wgpu::FilterMode::Linear,
        //     min_filter: wgpu::FilterMode::Linear,
        //     mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        //     compare: Some(wgpu::CompareFunction::LessEqual),
        //     lod_min_clamp: 0.0,
        //     lod_max_clamp: 100.0,
        //     ..Default::default()
        // });

        let mut bind_group_layouts: Vec<Option<&wgpu::BindGroupLayout>> = vec![
            Some(&uniform_bind_group_layout),
            Some(&texture_bind_group_layout),
        ];
        bind_group_layouts.extend(additional_bg_layouts.iter().map(Some));

        let render_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("render pipeline layout"),
                bind_group_layouts: &bind_group_layouts,
                immediate_size: 0,
            });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("render pipeline"),
            layout: Some(&render_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(Vertex::desc()), Some(TRANSFORM_MATRIX_DESC)],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: primitive_state,
            depth_stencil: Some(depth_stencil),
            multisample: multisample_state,
            multiview_mask: None,
            cache: None,
        });

        let gpu = Arc::new(GpuContext { device, queue });

        //generated by gemini
        let asset_root = {
            // env! evaluates at compile time, so it always catches CARGO_MANIFEST_DIR
            // regardless of how or where the executable is launched.
            if let Some(manifest_dir) = option_env!("CARGO_MANIFEST_DIR") {
                PathBuf::from(manifest_dir)
                    .parent()
                    .unwrap()
                    .join("resources")
            } else {
                // Fallback for standalone release distributions outside of cargo
                let mut exe_path = std::env::current_exe().expect("Error: failed to get exe path");
                exe_path.pop();
                exe_path.push("resources");
                exe_path
            }
        };

        Ok(Self {
            surface,
            gpu,
            enabled_features: *gpu_features,
            config,
            is_surface_configured: Mutex::new(false),
            window,
            render_pipeline,
            skybox_pipeline,
            skybox: None,
            texture_bind_group_layout,
            view_matrix,
            view_pose,
            projection_matrix,
            uniform_buffer,
            uniform_bind_group,
            additional_buffers: Arc::new(Mutex::new(Vec::new())),
            additional_buffer_slots: Vec::new(),
            additional_bg_layouts,
            additional_bg: Vec::new(),
            depth_texture,
            depth_view,
            scenes: Vec::new(),
            active_scene: None,
            asset_root,
            timestamp_start: Instant::now(),
            frame_timestamp_us: 0,
        })
    }

    pub fn add_mapped_buffer(&mut self, buffer: GpuBuffer, slot: u32) {
        if let Ok(mut buffers) = self.additional_buffers.lock() {
            buffers.push(buffer);
            self.additional_buffer_slots.push(slot);
        }
    }

    pub fn get_mapped_buffers(&self) -> Arc<Mutex<Vec<GpuBuffer>>> {
        return Arc::clone(&self.additional_buffers);
    }

    /// Binds a user-provided bind group. `layout_index` indexes the
    /// `additional_bind_group_layouts` passed to `ShaderConfig`.
    pub fn add_bind_group(&mut self, entries: &[wgpu::BindGroupEntry], layout_index: usize) {
        let desc = wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.additional_bg_layouts[layout_index],
            entries,
        };
        self.additional_bg
            .push(self.gpu.device.create_bind_group(&desc));
    }

    pub fn create_scene(&mut self) -> usize {
        self.scenes.push(Scene::new(self.gpu.clone()));
        self.active_scene = Some(self.scenes.len() - 1);
        self.scenes.len() - 1
    }

    pub fn set_active_scene(&mut self, scene: usize) {
        self.active_scene = Some(scene);
    }

    /// Creates a material that renders per-vertex colors without a texture.
    pub fn add_solid_material(&mut self, scene: usize) -> usize {
        self.scenes[scene].add_solid_material(&self.texture_bind_group_layout)
    }

    //use weird generic to allow passing by string or by std::path::Path
    pub fn add_scene_material<T: AsRef<std::path::Path>>(
        &mut self,
        scene: usize,
        texture_image_path: T,
    ) -> usize {
        let path = self.asset_root.join(texture_image_path);
        self.scenes[scene].add_material(&path.to_string_lossy(), &self.texture_bind_group_layout)
    }

    /// Loads an equirectangular panorama and renders it behind the scene.
    /// Relative paths are resolved under the renderer's `resources` directory.
    pub fn set_skybox<T: AsRef<std::path::Path>>(
        &mut self,
        image_path: T,
    ) -> Result<(), image::ImageError> {
        let path = self.asset_root.join(image_path);
        let skybox = skybox::Skybox::load(&self.gpu, &self.texture_bind_group_layout, &path)?;
        self.skybox = Some(skybox);
        Ok(())
    }

    pub fn add_scene_object(
        &mut self,
        scene: usize,
        material: usize,
        vertices: &[Vertex],
        indices: &[u32],
    ) -> usize {
        self.scenes[scene].materials[material].create_mesh(vertices, indices)
    }

    /// Adds a mesh backed by existing GPU buffers
    /// Vertex buffer must use Vertex layout and index buffer must be u32
    /// Renderer keeps handles to the buffers, so caller can drop them
    pub fn add_scene_object_from_buffers(
        &mut self,
        scene: usize,
        material: usize,
        vertex_buffer: wgpu::Buffer,
        index_buffer: wgpu::Buffer,
        index_offset: u32,
        num_indices: u32,
        base_vertex: u32,
    ) -> usize {
        self.scenes[scene].materials[material].create_mesh_from_buffers(
            vertex_buffer,
            index_buffer,
            index_offset,
            num_indices,
            base_vertex,
        )
    }

    pub fn add_object_instance(
        &mut self,
        scene: usize,
        material: usize,
        mesh: usize,
        transform: Mat4,
    ) -> usize {
        let material_ref = &mut self.scenes[scene].materials[material];
        material_ref.add_instance(transform, mesh);
        // Object { scene: scene as u16, material: material as u16, mesh: mesh as u16, index: material_ref.meshes.len() as u16 - 1 }
        material_ref.meshes[mesh].transformations.len() - 1
    }

    pub fn add_interpolated_object(
        &mut self,
        scene: usize,
        material: usize,
        mesh: usize,
        transform: &Transform,
    ) -> usize {
        let material = &mut self.scenes[scene].materials[material];
        material.add_interpolated_instance(transform, mesh);
        material.meshes[mesh].interpolated_poses.len() - 1
    }

    pub fn set_interpolated_target_position(
        &mut self,
        material: usize,
        mesh: usize,
        object: usize,
        new_target: Vec3,
        duration: u64,
    ) {
        let scene = match self.active_scene {
            None => return,
            Some(scene) => scene,
        };
        let mesh = &mut self.scenes[scene].materials[material].meshes[mesh];
        mesh.interpolated_poses[object].move_target_absolute(
            new_target,
            self.frame_timestamp_us,
            duration,
        );
    }

    pub fn update_frame_timestamp(&mut self) {
        let elapsed_since_start = Instant::now() - self.timestamp_start;
        self.frame_timestamp_us = elapsed_since_start.as_micros() as u64;
    }
    /// call this right before calling render()
    pub fn update_interpolations(&mut self) {
        let scene = match self.active_scene {
            None => return,
            Some(scene) => scene,
        };
        for material in &mut self.scenes[scene].materials {
            material.update_interpolations(self.frame_timestamp_us);
        }

        self.view_matrix = self.view_pose.interpolate(self.frame_timestamp_us);
        let view_proj_matrix = self.projection_matrix * self.view_matrix;
        let camera_uniform = CameraUniform {
            view_proj: view_proj_matrix,
            inv_view: self.view_matrix.inverse(),
            ray_scale: skybox_ray_scale(&self.projection_matrix),
        };
        self.gpu.queue.write_buffer(
            &self.uniform_buffer,
            0,
            bytemuck::cast_slice(&[camera_uniform]),
        );
    }

    pub fn render(&self) -> Result<(), utils::SurfaceError> {
        if let Ok(mut surface_configured) = self.is_surface_configured.lock()
            && !*surface_configured
        {
            self.surface.configure(&self.gpu.device, &self.config);
            *surface_configured = true;
        };

        // self.apply_camera_transform(Vec2 { x: 1.0, y: 1.0 }, 0.001);

        let output_maybe = self.surface.get_current_texture();
        let output = match output_maybe {
            wgpu::CurrentSurfaceTexture::Success(surface) => surface,
            wgpu::CurrentSurfaceTexture::Suboptimal(surface) => {
                if let Ok(mut surface_configured) = self.is_surface_configured.lock() {
                    *surface_configured = false;
                };
                surface
            }
            wgpu::CurrentSurfaceTexture::Timeout => return Err(SurfaceError::Timeout),
            wgpu::CurrentSurfaceTexture::Lost => return Err(SurfaceError::Lost),
            wgpu::CurrentSurfaceTexture::Occluded => return Err(SurfaceError::Occluded),
            wgpu::CurrentSurfaceTexture::Validation => return Err(SurfaceError::Validation),
            wgpu::CurrentSurfaceTexture::Outdated => return Err(SurfaceError::Outdated),
        };

        let scene = match self.active_scene {
            None => {
                println!("Warning: no scene selected, skipping rendering");
                return Ok(());
            }
            Some(scene_index) => &self.scenes[scene_index],
        };

        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });

        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.0,
                            g: 0.0,
                            b: 0.0,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });

            if let Ok(buffers) = self.additional_buffers.lock() {
                for i in 0..buffers.len() {
                    render_pass.set_vertex_buffer(
                        self.additional_buffer_slots[i],
                        buffers[i].buffer.slice(..),
                    );
                }
            }
            if let Some(skybox) = &self.skybox {
                render_pass.set_pipeline(&self.skybox_pipeline);
                render_pass.set_bind_group(0, &self.uniform_bind_group, &[]);
                skybox.render(&mut render_pass);
            }
            render_pass.set_pipeline(&self.render_pipeline);
            render_pass.set_bind_group(0, &self.uniform_bind_group, &[]); // need to be set once per render pass
            for i in 0..self.additional_bg.len() {
                render_pass.set_bind_group(i as u32 + 2, Some(&self.additional_bg[i]), &[]);
            }
            scene.render_materials(&mut render_pass);
        }

        self.gpu.queue.submit(std::iter::once(encoder.finish()));
        self.gpu.queue.present(output);

        Ok(())
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.gpu.device, &self.config);
        if let Ok(mut surface_configured) = self.is_surface_configured.lock() {
            *surface_configured = true;
        };

        let aspect_ratio = width as f32 / height as f32;
        let vfov = (FOV_AREA / aspect_ratio).sqrt().to_radians();
        self.projection_matrix = glam::camera::rh::proj::directx::perspective(
            vfov,
            aspect_ratio,
            NEAR_DISTANCE,
            FAR_DISTANCE,
        );

        (self.depth_texture, self.depth_view) =
            create_depth_texture(width, height, &self.gpu.device);
    }

    pub fn update_camera_transform(&mut self, position: &Vec3, orientation: &Quat, duration: u64) {
        // position is camera position expressed in global frame
        // transform it to camera frame by applying the inverse orientation of the camera
        let rotate_world_to_camera = orientation.inverse();
        let camera_position_local = rotate_world_to_camera * position;
        // invert it to get transformation from global frame to camera framevertex_buffer
        let position_transform_camera_frame = -camera_position_local;
        // inverse orientation transform is already correct for rotating world coordinates to camera frame:
        self.view_pose.update_target(
            &Transform {
                position: position_transform_camera_frame,
                rotation: rotate_world_to_camera,
                scale: Vec3 {
                    x: 1.0,
                    y: 1.0,
                    z: 1.0,
                },
            },
            self.frame_timestamp_us,
            duration,
        );
    }

    pub fn move_object(&mut self, material: usize, mesh: usize, object: usize, position: Vec3) {
        let material = &mut self.scenes[self.active_scene.unwrap()].materials[material];
        material.move_object_world(mesh, object, position);
    }

    pub fn get_window_dimensions(&self) -> (u32, u32) {
        return (self.config.width, self.config.height);
    }

    //for adding custom shaders or compute pipelines
    pub fn get_gpu_context(&self) -> Arc<GpuContext> {
        return Arc::clone(&self.gpu);
    }
}
