# Radiance Cascades

Real-time global illumination with **radiance cascades**, in C++20 and Vulkan, shaders in Slang.

This branch is the **3D** version and is a work in progress. The finished **2D** version lives on the [**2d**](https://github.com/bakjedev/radiance-cascades/tree/2d) branch.

![Radiance Cascades 2D](https://bakje.dev/assets/images/radiance_cascades/rc2d_thumbnail.png)

**[More info on bakje.dev](https://bakje.dev/projects/radiancecascades.html)**

## 2D results

Paint solid and emissive materials and the lighting is updated every frame with nice soft shadows: ~6ms on an RTX 3070 at 1024×1024, ~88M ray intervals per frame across 6 cascades.

- **Jump flood signed distance field:** calculates the nearest solid and empty pixel for every pixel, giving signed distances. Used for ray marching, skipping probes inside solids, and the falloff for lighting interiors of solids
- **Bilinear-fix merging:** every ray traces to the interval start of each of the 4 neighbouring probes in the next cascade, so the rays stay continuous when merged instead of skipping areas, (mostly) removing ringing artifacts at cascade boundaries
- **Morton-layout directions:** a ray’s 4 child directions live in a 2×2 texel block. A single hardware bilinear sample can then average them. Resulting in only 4 texture fetches per texel instead of 16, ~2ms saved
- **Profiled using Nsight:** 16x8 workgroups and memory reads moved out of the trace loop.

## Prerequisites
Requirements:

- Vulkan SDK ≥ 1.3
- Meson ≥ 1.1.0
- Ninja
- C++20 compiler
- `slangc`
- Python 3 (shader/asset build step)

## Build
```
meson setup build
meson compile -C build
```
