# honeycomb-3d

> Simple WGPU rendering engine

### Features:
- Multiple independent scenes
- Materials with solid colors or textures
- Adding more materials or meshes at runtime
- Instancing
- Pose interpolation, for having a render rate faster than update rate
- Custom shaders, but default shaders are also provided

Note: I'm basically only using this for my own purposes, I don't actually think its a good engine for general use, there are probably a LOT of improvements/ api changes that can be made. idk I just add features when I need them and refactor when it gets too annoying.

### Future plans
- Per-material shaders: right now they're global, adding a custom shader overwrites it for every scene and every material
- Add separate index types for scene/material/mesh so they can't get confused
- Light and shadow
