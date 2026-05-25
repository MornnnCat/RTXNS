/*
 * Copyright (c) 2015 - 2025, NVIDIA CORPORATION.  All rights reserved.
 *
 * NVIDIA CORPORATION and its licensors retain all intellectual property
 * and proprietary rights in and to this software, related documentation
 * and any modifications thereto.  Any use, reproduction, disclosure or
 * distribution of this software and related documentation without an express
 * license agreement from NVIDIA CORPORATION is strictly prohibited.
 */

#ifndef __NETWORK_CONFIG_H__
#define __NETWORK_CONFIG_H__

#define VECTOR_FORMAT half
#define TYPE_INTERPRETATION CoopVecComponentType::Float16

#define INPUT_FEATURES 5
#define INPUT_NEURONS (INPUT_FEATURES * 6)
#define OUTPUT_NEURONS 4
#define HIDDEN_NEURONS 32

struct NeuralConstants
{
    float4x4 viewProject;
    float4x4 view;
    float4 cameraPos;

    float4 lightDir;
    float4 lightIntensity;

    float4 baseColor;
    float specular;
    float roughness;
    float metallic;
    float padding;

    uint4 weightOffsets;
    uint4 biasOffsets;
};

#endif
