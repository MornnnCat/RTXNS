# NeuralBRDFDemo Run Failure Report

## Summary

`NeuralBRDFDemo.exe` currently does not launch reliably from double-click in the existing `build-codex` build.

## Findings

1. The current build is Vulkan-only.
   - `build-codex/CMakeCache.txt`: `DONUT_WITH_DX12=OFF`
   - `build-codex/CMakeCache.txt`: `DONUT_WITH_VULKAN=ON`

2. Forcing the app to default to `D3D12` caused:
   - `DeviceManager::Create: Unsupported GraphicsAPI (1)`
   - Reason: this binary was not compiled with DX12 support.

3. Vulkan startup still crashes.
   - Running `NeuralBRDFDemo.exe -vk` exits with `0xC0000005`
   - Running the app in a DX12-capable path previously stayed alive, which suggests the runtime failure is Vulkan-specific rather than general app logic.

4. One startup crash in app code was fixed during investigation.
   - Cause: `m_commandList` was used before creation in the updated network-loading path.
   - Status: fixed in source.

## Current Status

- The `Unsupported GraphicsAPI (1)` issue has been fixed in source by making the DX12 default conditional on build support.
- The Vulkan crash is not yet resolved.

## Recommended Next Step

Preferred:
- Reconfigure and rebuild `rtxns` with `DONUT_WITH_DX12=ON`, then run `NeuralBRDFDemo` on DX12.

Alternative:
- Continue debugging the Vulkan crash path in the current Vulkan-only build.
