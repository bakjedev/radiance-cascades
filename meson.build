project('radiance-cascades', 'cpp', version : '0.1', meson_version : '>=1.1.0',
        default_options : [
            'cpp_std=c++20',
            'warning_level=3',
            'werror=true',
            'buildtype=debug'
        ]
)

compiler = meson.get_compiler('cpp')
add_project_arguments(compiler.get_supported_arguments(
                          '-Wshadow', '-Wnon-virtual-dtor', '-Wold-style-cast', '-Wcast-align',
                          '-Wunused', '-Woverloaded-virtual', '-Wconversion', '-Wsign-conversion',
                          '-Wnull-dereference', '-Wdouble-promotion', '-Wformat=2',
                          '-Wimplicit-fallthrough', '-Wmisleading-indentation', '-Wduplicated-cond',
                          '-Wduplicated-branches', '-Wlogical-op', '-Wuseless-cast', '-Wsuggest-override'
                      ), language : 'cpp')

add_project_arguments('-DVULKAN_HPP_DISPATCH_LOADER_DYNAMIC=1', language : 'cpp')
add_project_arguments('-DGLM_FORCE_DEPTH_ZERO_TO_ONE', language : 'cpp')

framework_dep = dependency('framework', default_options : ['default_library=static'])

vulkan_dep = dependency('vulkan', include_type : 'system')
sdl3_dep = dependency('sdl3', include_type : 'system', default_options : ['default_library=static', 'werror=false', 'warning_level=0'])
vma_dep = dependency('VulkanMemoryAllocator', include_type : 'system')
imgui_dep = dependency('imgui', include_type : 'system', default_options : ['default_library=static'])
implot_dep = dependency('implot', include_type : 'system', default_options : ['default_library=static'])
glm_dep = dependency('glm', include_type : 'system', default_options : ['default_library=static'])
stb_dep = dependency('stb')
fastgltf_dep = dependency('fastgltf', include_type : 'system', default_options : ['default_library=static'])

if compiler.get_argument_syntax() == 'msvc'
    add_project_arguments('/external:anglebrackets', '/external:W0', language : 'cpp')
endif

sources = files(
    'src/main.cpp',
    'src/application.cpp',
    'src/window.cpp',
    'src/file_system.cpp',
    'src/input.cpp',
    'src/scene.cpp',
    'src/resource/types/shader_resource.cpp',
    'src/resource/types/image_resource.cpp',
    'src/resource/types/gltf_resource.cpp',
    'src/render/render_backend.cpp',
    'src/render/renderer_2d.cpp',
    'src/render/renderer_3d.cpp',
    'src/render/gpu_cascades.cpp',
    'src/vulkan/instance.cpp',
    'src/vulkan/device.cpp',
    'src/vulkan/swapchain.cpp',
    'src/vulkan/frame.cpp',
    'src/user_interface.cpp',
)

py = import('python').find_installation('python3')
slangc = find_program('slangc')

slang_args = ['-target', 'spirv', '-matrix-layout-column-major', '-g2', '-O3', '-fvk-use-entrypoint-name']

assets = custom_target('assets',
                       output : 'assets.stamp',
                       command : [py, files('scripts/build_assets.py'),
                                  '--src', meson.project_source_root() / 'assets',
                                  '--dst', meson.project_build_root() / 'assets',
                                  '--slangc', slangc,
                                  '--stamp', '@OUTPUT@',
                                  '--slangc-args', slang_args],
                       build_by_default : true,
                       build_always_stale : true,
                       console : true,
)

executable('radiance-cascades', sources, assets, dependencies : [framework_dep, vulkan_dep,
                                                                 sdl3_dep, vma_dep,
                                                                 imgui_dep, implot_dep,
                                                                 glm_dep, stb_dep,
                                                                 fastgltf_dep])
