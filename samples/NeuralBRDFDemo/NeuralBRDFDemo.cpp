/*
 * Copyright (c) 2015 - 2025, NVIDIA CORPORATION.  All rights reserved.
 *
 * NVIDIA CORPORATION and its licensors retain all intellectual property
 * and proprietary rights in and to this software, related documentation
 * and any modifications thereto.  Any use, reproduction, disclosure or
 * distribution of this software and related documentation without an express
 * license agreement from NVIDIA CORPORATION is strictly prohibited.
 */

#include <donut/app/ApplicationBase.h>
#include <donut/app/imgui_renderer.h>
#include <donut/app/DeviceManager.h>
#include <donut/core/log.h>
#include <donut/core/vfs/VFS.h>
#include <donut/engine/ShaderFactory.h>
#include <nvrhi/utils.h>

#include "DeviceUtils.h"
#include "DirectoryHelper.h"
#include "GeometryUtils.h"
#include "GraphicsResources.h"
#include "NeuralNetwork.h"

#include <format>

using namespace donut;
using namespace donut::math;

#include "NetworkConfig.h"

static const char* g_windowTitle = "RTX Neural Shading Demo: Disney BRDF Comparison";

struct UIData
{
    float lightIntensity = 1.f;
    float specular = 0.5f;
    float roughness = 0.4f;
    float metallic = 0.7f;
    float3 baseColor = float3(.82f, .67f, .16f);
};

struct PerfData
{
    int groundTruthTimeUs = 0;
    int neuralTimeUs = 0;
};

class NeuralBRDFDemo : public app::IRenderPass
{
public:
    NeuralBRDFDemo(app::DeviceManager* deviceManager, UIData* uiParams, PerfData* perfParams)
        : IRenderPass(deviceManager)
        , m_ui(uiParams)
        , m_perf(perfParams)
    {
    }

    bool Init()
    {
        m_networkUtils = std::make_shared<rtxns::NetworkUtilities>(GetDevice());
        m_commandList = GetDevice()->createCommandList();
        m_commandList->open();

        auto loadInferenceNetwork = [&](const std::filesystem::path& path,
                                        const char* uploadDebugName,
                                        const char* deviceDebugName,
                                        dm::uint4& weightOffsets,
                                        dm::uint4& biasOffsets,
                                        nvrhi::BufferHandle& hostBuffer,
                                        nvrhi::BufferHandle& deviceBuffer) -> bool
        {
            rtxns::HostNetwork network(m_networkUtils);
            if (!network.InitialiseFromFile(path.string()))
                return false;

            assert(network.GetNetworkLayout().networkLayers.size() == 4);
            rtxns::NetworkLayout deviceLayout = m_networkUtils->GetNewMatrixLayout(network.GetNetworkLayout(), rtxns::MatrixLayout::InferencingOptimal);

            weightOffsets = dm::uint4(
                deviceLayout.networkLayers[0].weightOffset,
                deviceLayout.networkLayers[1].weightOffset,
                deviceLayout.networkLayers[2].weightOffset,
                deviceLayout.networkLayers[3].weightOffset);
            biasOffsets = dm::uint4(
                deviceLayout.networkLayers[0].biasOffset,
                deviceLayout.networkLayers[1].biasOffset,
                deviceLayout.networkLayers[2].biasOffset,
                deviceLayout.networkLayers[3].biasOffset);

            const auto& params = network.GetNetworkParams();

            nvrhi::BufferDesc bufferDesc;
            bufferDesc.byteSize = params.size();
            bufferDesc.debugName = uploadDebugName;
            bufferDesc.initialState = nvrhi::ResourceStates::CopyDest;
            bufferDesc.keepInitialState = true;
            hostBuffer = GetDevice()->createBuffer(bufferDesc);

            bufferDesc = {};
            bufferDesc.byteSize = deviceLayout.networkByteSize;
            bufferDesc.canHaveRawViews = true;
            bufferDesc.canHaveUAVs = true;
            bufferDesc.debugName = deviceDebugName;
            bufferDesc.initialState = nvrhi::ResourceStates::UnorderedAccess;
            bufferDesc.keepInitialState = true;
            deviceBuffer = GetDevice()->createBuffer(bufferDesc);

            m_commandList->writeBuffer(hostBuffer, params.data(), params.size());
            m_networkUtils->ConvertWeights(network.GetNetworkLayout(), deviceLayout, hostBuffer, 0, deviceBuffer, 0, GetDevice(), m_commandList);
            m_commandList->setBufferState(deviceBuffer, nvrhi::ResourceStates::ShaderResource);
            return true;
        };


        if (!loadInferenceNetwork(GetLocalPath("assets/data") / "disney.ns.bin",
                                  "DisneyMLPParamsUploadBuffer",
                                  "DisneyMLPParamsByteAddressBuffer",
                                  m_weightOffsets,
                                  m_biasOffsets,
                                  m_mlpHostBuffer,
                                  m_mlpDeviceBuffer))
        {
            log::error("Failed to load pretrained neural BRDF weights.");
            return false;
        }

        std::filesystem::path frameworkShaderPath = app::GetDirectoryWithExecutable() / "shaders/framework" / app::GetShaderTypeName(GetDevice()->getGraphicsAPI());
        std::filesystem::path appShaderPath = app::GetDirectoryWithExecutable() / "shaders/NeuralBRDFDemo" / app::GetShaderTypeName(GetDevice()->getGraphicsAPI());

        std::shared_ptr<vfs::RootFileSystem> rootFS = std::make_shared<vfs::RootFileSystem>();
        rootFS->mount("/shaders/donut", frameworkShaderPath);
        rootFS->mount("/shaders/app", appShaderPath);

        m_shaderFactory = std::make_shared<engine::ShaderFactory>(GetDevice(), rootFS, "/shaders");
        m_vertexShader = m_shaderFactory->CreateShader("app/NeuralBRDFDemo", "main_vs", nullptr, nvrhi::ShaderType::Vertex);
        m_groundTruthShader = m_shaderFactory->CreateShader("app/NeuralBRDFDemo", "main_ps_groundtruth", nullptr, nvrhi::ShaderType::Pixel);
        m_neuralShader = m_shaderFactory->CreateShader("app/NeuralBRDFDemo", "main_ps_neural", nullptr, nvrhi::ShaderType::Pixel);

        if (!m_vertexShader || !m_groundTruthShader || !m_neuralShader)
            return false;

        auto [bigVertices, bigIndices] = GenerateSphere(0.5f, 64, 64);
        m_bigIndicesNum = int(bigIndices.size());

        m_constantBuffer = GetDevice()->createBuffer(
            nvrhi::utils::CreateStaticConstantBufferDesc(sizeof(NeuralConstants), "NeuralBRDFDemoConstants")
                .setInitialState(nvrhi::ResourceStates::ConstantBuffer)
                .setKeepInitialState(true));

        nvrhi::VertexAttributeDesc attributes[] = {
            nvrhi::VertexAttributeDesc().setName("POSITION").setFormat(nvrhi::Format::RGB32_FLOAT).setOffset(0).setBufferIndex(0).setElementStride(sizeof(Vertex)),
            nvrhi::VertexAttributeDesc().setName("NORMAL").setFormat(nvrhi::Format::RGB32_FLOAT).setOffset(0).setBufferIndex(1).setElementStride(sizeof(Vertex)),
        };
        m_inputLayout = GetDevice()->createInputLayout(attributes, uint32_t(std::size(attributes)), m_vertexShader);

        // 澶х悆椤剁偣/绱㈠紩缂撳啿
        nvrhi::BufferDesc vertexBufferDesc;
        vertexBufferDesc.byteSize = bigVertices.size() * sizeof(bigVertices[0]);
        vertexBufferDesc.isVertexBuffer = true;
        vertexBufferDesc.debugName = "BigVertexBuffer";
        vertexBufferDesc.initialState = nvrhi::ResourceStates::CopyDest;
        m_bigVertexBuffer = GetDevice()->createBuffer(vertexBufferDesc);
        m_commandList->beginTrackingBufferState(m_bigVertexBuffer, nvrhi::ResourceStates::CopyDest);
        m_commandList->writeBuffer(m_bigVertexBuffer, bigVertices.data(), bigVertices.size() * sizeof(bigVertices[0]));
        m_commandList->setPermanentBufferState(m_bigVertexBuffer, nvrhi::ResourceStates::VertexBuffer);

        nvrhi::BufferDesc indexBufferDesc;
        indexBufferDesc.byteSize = bigIndices.size() * sizeof(bigIndices[0]);
        indexBufferDesc.isIndexBuffer = true;
        indexBufferDesc.debugName = "BigIndexBuffer";
        indexBufferDesc.initialState = nvrhi::ResourceStates::CopyDest;
        m_bigIndexBuffer = GetDevice()->createBuffer(indexBufferDesc);
        m_commandList->beginTrackingBufferState(m_bigIndexBuffer, nvrhi::ResourceStates::CopyDest);
        m_commandList->writeBuffer(m_bigIndexBuffer, bigIndices.data(), bigIndices.size() * sizeof(bigIndices[0]));
        m_commandList->setPermanentBufferState(m_bigIndexBuffer, nvrhi::ResourceStates::IndexBuffer);

        // 灏忕悆椤剁偣/绱㈠紩缂撳啿
        m_commandList->commitBarriers();
        m_commandList->close();
        GetDevice()->executeCommandList(m_commandList);

        nvrhi::BindingSetDesc bindingSetDesc;
        bindingSetDesc.bindings = {
            nvrhi::BindingSetItem::ConstantBuffer(0, m_constantBuffer),
            nvrhi::BindingSetItem::RawBuffer_SRV(0, m_mlpDeviceBuffer)
        };

        if (!nvrhi::utils::CreateBindingSetAndLayout(GetDevice(), nvrhi::ShaderType::All, 0, bindingSetDesc, m_bindingLayout, m_bindingSet))
        {
            log::error("Couldn't create binding layout for NeuralBRDFDemo.");
            return false;
        }

        m_groundTruthTimer = GetDevice()->createTimerQuery();
        m_neuralTimer = GetDevice()->createTimerQuery();
        return true;
    }

    std::shared_ptr<engine::ShaderFactory> GetShaderFactory() const
    {
        return m_shaderFactory;
    }

    bool MousePosUpdate(double xpos, double ypos) override
    {
        if (m_pressedFlag)
        {
            float2 delta = float2(float(xpos), float(ypos)) - m_currentXY;
            float a, e, d;
            cartesianToSpherical(m_lightDir, a, e, d);
            a += delta.x * 0.01f;
            e += delta.y * 0.01f;
            m_lightDir = sphericalToCartesian(a, e, d);
        }

        m_currentXY = float2(float(xpos), float(ypos));
        return true;
    }

    bool MouseButtonUpdate(int button, int action, int mods) override
    {
        m_pressedFlag = action == 1;
        return true;
    }

    void Animate(float seconds) override
    {
        int gtTime = int(GetDevice()->getTimerQueryTime(m_groundTruthTimer) * 1000000);
        int neuralTime = int(GetDevice()->getTimerQueryTime(m_neuralTimer) * 1000000);
        if (gtTime != 0 || neuralTime != 0)
        {
            m_extraStatus = std::format(" - GT {:3d}us | Neural {:3d}us", gtTime, neuralTime);
            m_perf->groundTruthTimeUs = gtTime;
            m_perf->neuralTimeUs = neuralTime;
        }

        GetDeviceManager()->SetInformativeWindowTitle(g_windowTitle, true, m_extraStatus.c_str());
    }

    void BackBufferResizing() override
    {
        m_groundTruthPipeline = nullptr;
        m_neuralPipeline = nullptr;
    }

    void Render(nvrhi::IFramebuffer* framebuffer) override
    {
        const nvrhi::FramebufferInfoEx& fbinfo = framebuffer->getFramebufferInfo();
        const float width = float(fbinfo.width);
        const float height = float(fbinfo.height);
        const bool updateStat = GetDeviceManager()->GetCurrentBackBufferIndex() % 100 == 0;
        const float gutter = 8.f;
        const float panelWidth = (width - gutter) * 0.5f;
        const float squareSize = std::min(panelWidth, height) * 0.9f;
        const float horizontalPadding = (panelWidth - squareSize) * 0.5f;
        const float verticalPadding = (height - squareSize) * 0.5f;

        if (!m_groundTruthPipeline || !m_neuralPipeline)
        {
            nvrhi::GraphicsPipelineDesc psoDesc;
            psoDesc.VS = m_vertexShader;
            psoDesc.inputLayout = m_inputLayout;
            psoDesc.bindingLayouts = { m_bindingLayout };
            psoDesc.primType = nvrhi::PrimitiveType::TriangleList;
            psoDesc.renderState.depthStencilState.depthTestEnable = false;

            psoDesc.PS = m_groundTruthShader;
            m_groundTruthPipeline = GetDevice()->createGraphicsPipeline(psoDesc, framebuffer->getFramebufferInfo());

            psoDesc.PS = m_neuralShader;
            m_neuralPipeline = GetDevice()->createGraphicsPipeline(psoDesc, framebuffer->getFramebufferInfo());
        }

        m_commandList->open();
        nvrhi::utils::ClearColorAttachment(m_commandList, framebuffer, 0, nvrhi::Color(0.f));

        NeuralConstants constants{};
        constants.cameraPos = float4(0, 0, 2, 0);
        constants.lightDir = float4(m_lightDir, 1.f);
        constants.lightIntensity = float4(m_ui->lightIntensity);
        constants.baseColor = float4(m_ui->baseColor.x, m_ui->baseColor.y, m_ui->baseColor.z, 1.f);
        constants.specular = m_ui->specular;
        constants.roughness = m_ui->roughness;
        constants.metallic = m_ui->metallic;
        constants.weightOffsets = m_weightOffsets;
        constants.biasOffsets = m_biasOffsets;

        float3 cameraUp(0, 1, 0);
        float4 viewDir(0, 0, -1, 0);
        constants.view = affineToHomogeneous(translation(-constants.cameraPos.xyz()) * lookatZ(-viewDir.xyz(), cameraUp));
        constants.viewProject = constants.view * perspProjD3DStyle(radians(67.4f), 1.0f, 0.1f, 10.f);
        m_commandList->writeBuffer(m_constantBuffer, &constants, sizeof(constants));

        nvrhi::GraphicsState state;
        state.bindings = { m_bindingSet };
        state.framebuffer = framebuffer;

        nvrhi::DrawArguments bigArgs;
        bigArgs.vertexCount = m_bigIndicesNum;

        // 鍥涗釜璞￠檺瑙嗗彛锛氬乏涓娿€佸彸涓娿€佸乏涓嬨€佸彸涓?
        const float leftColumnX = horizontalPadding;
        const float rightColumnX = panelWidth + gutter + horizontalPadding;
        const nvrhi::Viewport leftViewport(leftColumnX, leftColumnX + squareSize, verticalPadding, verticalPadding + squareSize, 0.f, 1.f);
        const nvrhi::Viewport rightViewport(rightColumnX, rightColumnX + squareSize, verticalPadding, verticalPadding + squareSize, 0.f, 1.f);

        // 宸︿笂锛欸round Truth Disney (澶х悆)
        state.indexBuffer = { m_bigIndexBuffer, nvrhi::Format::R32_UINT, 0 };
        state.vertexBuffers = {
            { m_bigVertexBuffer, 0, offsetof(Vertex, position) },
            { m_bigVertexBuffer, 1, offsetof(Vertex, normal) },
        };
        if (updateStat)
            GetDevice()->resetTimerQuery(m_groundTruthTimer);
        if (updateStat)
            m_commandList->beginTimerQuery(m_groundTruthTimer);
        state.pipeline = m_groundTruthPipeline;
        state.viewport = nvrhi::ViewportState();
        state.viewport.addViewportAndScissorRect(leftViewport);
        m_commandList->setGraphicsState(state);
        m_commandList->drawIndexed(bigArgs);
        if (updateStat)
            m_commandList->endTimerQuery(m_groundTruthTimer);

        // 鍙充笂锛歂eural BRDF (澶х悆)
        if (updateStat)
            GetDevice()->resetTimerQuery(m_neuralTimer);
        if (updateStat)
            m_commandList->beginTimerQuery(m_neuralTimer);
        state.pipeline = m_neuralPipeline;
        state.viewport = nvrhi::ViewportState();
        state.viewport.addViewportAndScissorRect(rightViewport);
        m_commandList->setGraphicsState(state);
        m_commandList->drawIndexed(bigArgs);
        if (updateStat)
            m_commandList->endTimerQuery(m_neuralTimer);


        m_commandList->close();
        GetDevice()->executeCommandList(m_commandList);
    }

private:
    UIData* m_ui = nullptr;
    PerfData* m_perf = nullptr;
    std::string m_extraStatus;
    float3 m_lightDir{ -0.761f, -0.467f, -0.450f };
    float2 m_currentXY{};
    bool m_pressedFlag = false;
    int m_bigIndicesNum = 0;

    dm::uint4 m_weightOffsets;
    dm::uint4 m_biasOffsets;

    nvrhi::TimerQueryHandle m_groundTruthTimer;
    nvrhi::TimerQueryHandle m_neuralTimer;
    nvrhi::ShaderHandle m_vertexShader;
    nvrhi::ShaderHandle m_groundTruthShader;
    nvrhi::ShaderHandle m_neuralShader;
    nvrhi::BufferHandle m_constantBuffer;
    nvrhi::BufferHandle m_mlpHostBuffer;
    nvrhi::BufferHandle m_mlpDeviceBuffer;
    nvrhi::BufferHandle m_bigVertexBuffer;
    nvrhi::BufferHandle m_bigIndexBuffer;
    nvrhi::InputLayoutHandle m_inputLayout;
    nvrhi::BindingLayoutHandle m_bindingLayout;
    nvrhi::BindingSetHandle m_bindingSet;
    nvrhi::GraphicsPipelineHandle m_groundTruthPipeline;
    nvrhi::GraphicsPipelineHandle m_neuralPipeline;
    nvrhi::CommandListHandle m_commandList;

    std::shared_ptr<engine::ShaderFactory> m_shaderFactory;
    std::shared_ptr<rtxns::NetworkUtilities> m_networkUtils;
};

class UserInterface : public app::ImGui_Renderer
{
public:
    UserInterface(app::DeviceManager* deviceManager, UIData* uiParams, PerfData* perfParams, int backBufferWidth, int backBufferHeight)
        : ImGui_Renderer(deviceManager)
        , m_ui(uiParams)
        , m_perf(perfParams)
        , m_backBufferWidth(backBufferWidth)
        , m_backBufferHeight(backBufferHeight)
    {
        ImGui::GetIO().IniFilename = nullptr;
    }

    void buildUI() override
    {
        const float width = float(m_backBufferWidth);
        const float height = float(m_backBufferHeight);
        const float gutter = 8.f;
        const float panelWidth = (width - gutter) * 0.5f;

        // 鎺у埗闈㈡澘
        ImGui::SetNextWindowPos(ImVec2(10.f, 10.f), 0);
        ImGui::Begin("Neural BRDF Demo", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
        ImGui::Separator();
        ImGui::SliderFloat("Light Intensity", &m_ui->lightIntensity, 0.f, 20.f);
        ImGui::ColorEdit3("Base Color", &m_ui->baseColor.x);
        ImGui::SliderFloat("Specular", &m_ui->specular, 0.f, 1.f);
        ImGui::SliderFloat("Roughness", &m_ui->roughness, 0.05f, 1.f);
        ImGui::SliderFloat("Metallic", &m_ui->metallic, 0.f, 1.f);
        ImGui::TextUnformatted("Drag with mouse to rotate the light.");
        ImGui::End();

        const float labelY = height * 0.5f + 20.f;

        // 宸︿笂锛欸round Truth Disney 淇℃伅
        ImVec2 leftTopTextPos(panelWidth * 0.5f - 80.f, labelY);
        ImGui::SetNextWindowPos(leftTopTextPos, 0);
        ImGui::Begin("LeftTopInfo", nullptr, 
            ImGuiWindowFlags_NoTitleBar | 
            ImGuiWindowFlags_NoResize | 
            ImGuiWindowFlags_NoMove | 
            ImGuiWindowFlags_NoScrollbar |
            ImGuiWindowFlags_AlwaysAutoResize |
            ImGuiWindowFlags_NoBackground);
        ImGui::TextColored(ImVec4(1.0f, 0.85f, 0.4f, 1.0f), "Ground Truth Disney");
        if (m_perf->groundTruthTimeUs > 0)
            ImGui::TextColored(ImVec4(0.6f, 1.0f, 0.6f, 1.0f), "%d us", m_perf->groundTruthTimeUs);
        ImGui::End();

        // 鍙充笂锛歂eural BRDF 淇℃伅
        ImVec2 rightTopTextPos(panelWidth + gutter + panelWidth * 0.5f - 60.f, labelY);
        ImGui::SetNextWindowPos(rightTopTextPos, 0);
        ImGui::Begin("RightTopInfo", nullptr, 
            ImGuiWindowFlags_NoTitleBar | 
            ImGuiWindowFlags_NoResize | 
            ImGuiWindowFlags_NoMove | 
            ImGuiWindowFlags_NoScrollbar |
            ImGuiWindowFlags_AlwaysAutoResize |
            ImGuiWindowFlags_NoBackground);
        ImGui::TextColored(ImVec4(0.4f, 0.8f, 1.0f, 1.0f), "Neural BRDF");
        if (m_perf->neuralTimeUs > 0)
            ImGui::TextColored(ImVec4(0.6f, 1.0f, 0.6f, 1.0f), "%d us", m_perf->neuralTimeUs);
        ImGui::End();
    }

private:
    UIData* m_ui = nullptr;
    PerfData* m_perf = nullptr;
    int m_backBufferWidth;
    int m_backBufferHeight;
};

#ifdef WIN32
int WINAPI WinMain(_In_ HINSTANCE hInstance, _In_opt_ HINSTANCE hPrevInstance, _In_ LPSTR lpCmdLine, _In_ int nCmdShow)
#else
int main(int __argc, const char** __argv)
#endif
{
    nvrhi::GraphicsAPI graphicsApi = app::GetGraphicsAPIFromCommandLine(__argc, __argv);
#if DONUT_WITH_DX12
    if (__argc <= 1)
    {
        graphicsApi = nvrhi::GraphicsAPI::D3D12;
    }
#endif
    if (graphicsApi == nvrhi::GraphicsAPI::D3D11)
    {
        log::error("This sample does not support D3D11");
        return 1;
    }

    std::unique_ptr<app::DeviceManager> deviceManager(app::DeviceManager::Create(graphicsApi));

    app::DeviceCreationParameters deviceParams;
    deviceParams.backBufferWidth = deviceParams.backBufferHeight;

#ifdef _DEBUG
    deviceParams.enableDebugRuntime = true;
    deviceParams.enableGPUValidation = false;
    deviceParams.enableNvrhiValidationLayer = true;
#endif

    SetCoopVectorExtensionParameters(deviceParams, graphicsApi, true, g_windowTitle);

    if (!deviceManager->CreateWindowDeviceAndSwapChain(deviceParams, g_windowTitle))
    {
        if (graphicsApi == nvrhi::GraphicsAPI::VULKAN)
            log::fatal("Cannot initialize a graphics device with the requested parameters. Please try a NVIDIA driver version greater than 570");
        if (graphicsApi == nvrhi::GraphicsAPI::D3D12)
            log::fatal("Cannot initialize a graphics device with the requested parameters. Please use the Shader Model 6-9-Preview Driver, link in the README");
        return 1;
    }

    auto graphicsResources = std::make_unique<rtxns::GraphicsResources>(deviceManager->GetDevice());
    if (!graphicsResources->GetCoopVectorFeatures().inferenceSupported && !graphicsResources->GetCoopVectorFeatures().fp16InferencingSupported)
    {
        log::fatal("Not all required Coop Vector features are available");
        return 1;
    }

    UIData uiData;
    PerfData perfData;
    NeuralBRDFDemo demo(deviceManager.get(), &uiData, &perfData);
    UserInterface gui(deviceManager.get(), &uiData, &perfData, deviceParams.backBufferWidth, deviceParams.backBufferHeight);

    if (demo.Init() && gui.Init(demo.GetShaderFactory()))
    {
        deviceManager->AddRenderPassToBack(&demo);
        deviceManager->AddRenderPassToBack(&gui);
        deviceManager->RunMessageLoop();
        deviceManager->RemoveRenderPass(&gui);
        deviceManager->RemoveRenderPass(&demo);
    }

    deviceManager->Shutdown();
    return 0;
}

