/*
 * Copyright (c) 2015 - 2025, NVIDIA CORPORATION.  All rights reserved.
 *
 * NVIDIA CORPORATION and its licensors retain all intellectual property
 * and proprietary rights in and to this software, related documentation
 * and any modifications thereto.  Any use, reproduction, disclosure or
 * distribution of this software and related documentation without an express
 * license agreement from NVIDIA CORPORATION is strictly prohibited.
 */

import CooperativeVectorFunctions;
import Utils;
import LinearOps;
import Disney;

#include "NetworkConfig.h"
#include <donut/shaders/binding_helpers.hlsli>

DECLARE_CBUFFER(NeuralConstants, gConst, 0, 0);
ByteAddressBuffer gMLPParams : REGISTER_SRV(0, 0);

struct VertexIn
{
    float3 pos : POSITION;
    float3 norm : NORMAL;
};

struct VertexOut
{
    float4 pos : SV_Position;
    float3 norm : NORMAL;
    float3 view : VIEW;
};

[shader("vertex")]
void main_vs(VertexIn vIn, out VertexOut vOut)
{
    vOut.pos = mul(float4(vIn.pos, 1), gConst.viewProject);
    vOut.norm = vIn.norm;
    vOut.view = gConst.cameraPos.xyz - vIn.pos;
}

float3 ShadeDisney(float4 outParams, float NdotL)
{
    float3 Cdlin = float3(pow(gConst.baseColor.r, 2.2), pow(gConst.baseColor.g, 2.2), pow(gConst.baseColor.b, 2.2));
    float3 Cspec0 = lerp(gConst.specular * .08f * float3(1, 1, 1), Cdlin, gConst.metallic);
    float3 brdfn = outParams.x * Cdlin * (1 - gConst.metallic) + outParams.y * lerp(Cspec0, float3(1), outParams.z) + outParams.w;
    float3 direct = brdfn * NdotL * gConst.lightIntensity.rgb;
    float3 ambient = Cdlin * 0.08f;
    return direct + ambient;
}

float4 DisneyMLP(float NdotL, float NdotV, float NdotH, float LdotH, float roughness)
{
    uint4 weightOffsets = gConst.weightOffsets;
    uint4 biasOffsets = gConst.biasOffsets;

    CoopVec<VECTOR_FORMAT, INPUT_NEURONS> inputParams;
    CoopVec<VECTOR_FORMAT, HIDDEN_NEURONS> hiddenParams;
    CoopVec<VECTOR_FORMAT, OUTPUT_NEURONS> outputParams;

    float params[INPUT_FEATURES] = { NdotL, NdotV, NdotH, LdotH, roughness };
    inputParams = rtxns::EncodeFrequency<half, INPUT_FEATURES>(params);

    hiddenParams = rtxns::LinearOp<VECTOR_FORMAT, HIDDEN_NEURONS, INPUT_NEURONS>(
        inputParams, gMLPParams, weightOffsets[0], biasOffsets[0], CoopVecMatrixLayout::InferencingOptimal, TYPE_INTERPRETATION);
    hiddenParams = rtxns::relu(hiddenParams);

    hiddenParams = rtxns::LinearOp<VECTOR_FORMAT, HIDDEN_NEURONS, HIDDEN_NEURONS>(
        hiddenParams, gMLPParams, weightOffsets[1], biasOffsets[1], CoopVecMatrixLayout::InferencingOptimal, TYPE_INTERPRETATION);
    hiddenParams = rtxns::relu(hiddenParams);

    hiddenParams = rtxns::LinearOp<VECTOR_FORMAT, HIDDEN_NEURONS, HIDDEN_NEURONS>(
        hiddenParams, gMLPParams, weightOffsets[2], biasOffsets[2], CoopVecMatrixLayout::InferencingOptimal, TYPE_INTERPRETATION);
    hiddenParams = rtxns::relu(hiddenParams);

    outputParams = rtxns::LinearOp<VECTOR_FORMAT, OUTPUT_NEURONS, HIDDEN_NEURONS>(
        hiddenParams, gMLPParams, weightOffsets[3], biasOffsets[3], CoopVecMatrixLayout::InferencingOptimal, TYPE_INTERPRETATION);
    outputParams = exp(outputParams);

    return float4(outputParams[0], outputParams[1], outputParams[2], outputParams[3]);
}

void PrepareInputs(VertexOut vOut, out float NdotL, out float NdotV, out float NdotH, out float LdotH)
{
    float3 view = normalize(vOut.view);
    float3 norm = normalize(vOut.norm);
    float3 h = normalize(-gConst.lightDir.xyz + view);

    NdotL = max(0.f, dot(norm, -gConst.lightDir.xyz));
    NdotV = max(0.f, dot(norm, view));
    NdotH = max(0.f, dot(norm, h));
    LdotH = max(0.f, dot(h, -gConst.lightDir.xyz));
}

[shader("fragment")]
void main_ps_groundtruth(VertexOut vOut, out float4 o_color : SV_Target0)
{
    float NdotL, NdotV, NdotH, LdotH;
    PrepareInputs(vOut, NdotL, NdotV, NdotH, LdotH);

    float4 outParams = Disney(NdotL, NdotV, NdotH, LdotH, gConst.roughness);
    o_color = float4(ShadeDisney(outParams, NdotL), 1.f);
}

[shader("fragment")]
void main_ps_neural(VertexOut vOut, out float4 o_color : SV_Target0)
{
    float NdotL, NdotV, NdotH, LdotH;
    PrepareInputs(vOut, NdotL, NdotV, NdotH, LdotH);

    float4 outParams = DisneyMLP(NdotL, NdotV, NdotH, LdotH, gConst.roughness);
    o_color = float4(ShadeDisney(outParams, NdotL), 1.f);
}
