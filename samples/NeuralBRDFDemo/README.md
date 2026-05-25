# Neural BRDF Demo

This sample demonstrates RTX Neural Shading with a Disney BRDF comparison.

## Layout

The demo renders 2 spheres side by side:

| Position | Rendering Mode | Description |
|----------|---------------|-------------|
| Left | Ground Truth Disney | Traditional Disney BRDF calculation |
| Right | Neural BRDF | Neural network approximation of Disney BRDF |

## Features

- Comparison between traditional mathematical BRDF and neural approximation
- Interactive material parameters: roughness, metallic, specular, base color, and light intensity
- Per-view GPU timing shown in the UI
- Mouse drag rotates the light direction

## Neural Network Architecture

- Input: 5 features (NdotL, NdotV, NdotH, LdotH, roughness)
- Hidden: 3 layers x 32 neurons
- Output: 4 channels (BRDF parameters)
- Activation: ReLU for hidden layers, Exp for output

## Performance Display

Each view displays its rendering mode and GPU time in microseconds:

- GT: Ground Truth Disney
- Neural: Neural BRDF

## Files

- `NeuralBRDFDemo.cpp` - Main application
- `NeuralBRDFDemo.slang` - Traditional and neural Disney BRDF shaders
- `NetworkConfig.h` - Network configuration

## Weight Files

- `assets/data/disney.ns.bin` - Pretrained Disney BRDF network

## Requirements

- NVIDIA RTX 20 series or newer
- Vulkan with VK_NV_cooperative_vector support, or DX12 with the required cooperative vector support
- Driver version 570 or later
