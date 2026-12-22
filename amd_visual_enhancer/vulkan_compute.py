"""Just enough Vulkan to run a fixed list of compute shaders."""

from __future__ import annotations

import hashlib
import os
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import vulkan as vk

from .errors import EnhancerError
from .gpu import Gpu

COOPERATIVE = "VK_KHR_cooperative_matrix"
REQUIRE_FULL_SUBGROUPS = 2  # VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT, missing in the binding
GROUPS_X = 4096  # dispatches are folded into two dimensions: one is limited to 65535
TIMEOUT = 60 * 10**9


def cache_dir() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "amd-visual-enhancer" / "shaders"


def compile_shader(source: str, defines: dict) -> bytes:
    text = source.replace("\n", "\n" + "".join(f"#define {k} {v}\n" for k, v in defines.items()), 1)
    path = cache_dir() / f"{hashlib.sha256(text.encode()).hexdigest()[:32]}.spv"
    if path.exists():
        return path.read_bytes()
    try:
        done = subprocess.run(["glslc", "-fshader-stage=compute", "--target-env=vulkan1.3", "-O", "-", "-o", "-"],
                              input=text.encode(), capture_output=True)  # fmt: skip
    except FileNotFoundError:
        raise EnhancerError("glslc is missing. Install it with: sudo pacman -S shaderc") from None
    if done.returncode:
        raise EnhancerError(f"A shader did not compile: {done.stderr.decode()[:2000]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f".{os.getpid()}.{id(text)}")
    partial.write_bytes(done.stdout)
    partial.replace(path)
    return done.stdout


@dataclass(eq=False)
class Buffer:
    handle: object
    memory: object
    size: int
    offset: int = 0
    view: np.ndarray | None = None  # only for buffers the CPU can see

    def part(self, offset: int, size: int) -> "Buffer":
        return Buffer(self.handle, None, size, self.offset + offset)


@dataclass(eq=False)
class Pipeline:
    handle: object
    layout: object
    set_layout: object
    bindings: int
    local: int


@dataclass(frozen=True)
class MatrixShape:
    """One matrix multiplication the GPU has hardware for: (m x k) * (k x n)."""

    m: int
    n: int
    k: int
    subgroup: int


class Device:
    def __init__(self, gpu: Gpu):
        # Structures are kept in variables throughout: the binding does not keep nested ones alive by itself.
        app = vk.VkApplicationInfo(pApplicationName="amd-visual-enhancer", apiVersion=vk.VK_MAKE_VERSION(1, 3, 0))
        self._instance = vk.vkCreateInstance(vk.VkInstanceCreateInfo(pApplicationInfo=app), None)
        self._device = None
        self._owned: list[tuple] = []
        try:
            self._open(gpu)
        except vk.VkError as error:
            self.close()
            raise EnhancerError(f"Vulkan could not open {gpu.name}: {error!r}") from error

    def _open(self, gpu: Gpu) -> None:
        for physical in vk.vkEnumeratePhysicalDevices(self._instance):
            properties = vk.vkGetPhysicalDeviceProperties(physical)
            if (properties.vendorID, properties.deviceID) == (gpu.vendor, gpu.device):
                break
        else:
            raise EnhancerError(f"Vulkan does not list {gpu.name}")
        self._physical = physical
        self._alignment = max(256, properties.limits.minStorageBufferOffsetAlignment)
        self.max_buffer = properties.limits.maxStorageBufferRange
        extensions = {e.extensionName for e in vk.vkEnumerateDeviceExtensionProperties(physical, None)}
        self.shapes = self._matrix_shapes() if COOPERATIVE in extensions else []

        features = None
        if self.shapes:
            features = vk.VkPhysicalDeviceCooperativeMatrixFeaturesKHR(cooperativeMatrix=vk.VK_TRUE)
        features = vk.VkPhysicalDeviceVulkan13Features(
            pNext=features, subgroupSizeControl=vk.VK_TRUE, computeFullSubgroups=vk.VK_TRUE, maintenance4=vk.VK_TRUE
        )
        features = vk.VkPhysicalDeviceVulkan12Features(
            pNext=features, shaderFloat16=vk.VK_TRUE, vulkanMemoryModel=vk.VK_TRUE
        )
        features = vk.VkPhysicalDeviceVulkan11Features(pNext=features, storageBuffer16BitAccess=vk.VK_TRUE)
        families = vk.vkGetPhysicalDeviceQueueFamilyProperties(physical)
        compute = [i for i, f in enumerate(families) if f.queueFlags & vk.VK_QUEUE_COMPUTE_BIT]
        # A compute-only queue lets the desktop keep drawing.
        family = min(compute, key=lambda i: (bool(families[i].queueFlags & vk.VK_QUEUE_GRAPHICS_BIT), i))
        queue = vk.VkDeviceQueueCreateInfo(queueFamilyIndex=family, pQueuePriorities=[0.5])
        self._device = vk.vkCreateDevice(physical, vk.VkDeviceCreateInfo(
            pNext=features,
            pQueueCreateInfos=[queue],
            ppEnabledExtensionNames=[COOPERATIVE] if self.shapes else [],
            pEnabledFeatures=vk.VkPhysicalDeviceFeatures(shaderInt16=vk.VK_TRUE),
        ), None)  # fmt: skip
        self._queue = vk.vkGetDeviceQueue(self._device, family, 0)
        self._commands = vk.vkCreateCommandPool(self._device, vk.VkCommandPoolCreateInfo(queueFamilyIndex=family), None)
        self._memory = vk.vkGetPhysicalDeviceMemoryProperties(physical)
        self._fence = vk.vkCreateFence(self._device, vk.VkFenceCreateInfo(), None)

    def _matrix_shapes(self) -> list[MatrixShape]:
        sizes = vk.VkPhysicalDeviceSubgroupSizeControlProperties()
        vk.vkGetPhysicalDeviceProperties2(self._physical, vk.VkPhysicalDeviceProperties2(pNext=sizes))
        subgroups = [s for s in (8, 16, 32, 64, 128) if sizes.minSubgroupSize <= s <= sizes.maxSubgroupSize]
        query = vk.vkGetInstanceProcAddr(self._instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR")
        half = vk.VK_COMPONENT_TYPE_FLOAT16_KHR
        found = []
        for p in query(self._physical):
            if (p.AType, p.BType, p.CType, p.ResultType) != (half,) * 4 or p.scope != vk.VK_SCOPE_SUBGROUP_KHR:
                continue
            # Every matrix of the network divides evenly by 16, and rows are handled up to 16 at a time.
            if p.MSize in (4, 8, 16) and p.NSize in (8, 16) and p.KSize in (8, 16) and not p.saturatingAccumulation:
                found += [MatrixShape(p.MSize, p.NSize, p.KSize, s) for s in subgroups]
        return found

    # -- memory -----------------------------------------------------------------------------

    def buffer(self, size: int, host: bool = False) -> Buffer:
        size = -(-size // self._alignment) * self._alignment
        usage = vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT
        handle = vk.vkCreateBuffer(self._device, vk.VkBufferCreateInfo(
            size=size, usage=usage | vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT, sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE
        ), None)  # fmt: skip
        needs = vk.vkGetBufferMemoryRequirements(self._device, handle)
        local, visible = vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
        coherent, cached = vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT
        wishes = [visible | coherent | cached, visible | coherent] if host else [local, 0]
        try:
            for wish in wishes:
                for index in range(self._memory.memoryTypeCount):
                    flags = self._memory.memoryTypes[index].propertyFlags
                    if needs.memoryTypeBits >> index & 1 and flags & wish == wish:
                        memory = self._allocate(needs.size, index)
                        if memory is None:
                            continue
                        vk.vkBindBufferMemory(self._device, handle, memory, 0)
                        view = None
                        if host:
                            view = np.frombuffer(vk.vkMapMemory(self._device, memory, 0, size, 0), np.uint8)
                        return Buffer(handle, memory, size, 0, view)
            raise EnhancerError("Not enough GPU memory for neural rendering at this size. Lower --neural-size.")
        except BaseException:
            vk.vkDestroyBuffer(self._device, handle, None)
            raise

    def _allocate(self, size: int, index: int):
        try:
            return vk.vkAllocateMemory(
                self._device, vk.VkMemoryAllocateInfo(allocationSize=size, memoryTypeIndex=index), None
            )
        except (vk.VkErrorOutOfDeviceMemory, vk.VkErrorOutOfHostMemory):
            return None

    def free(self, buffer: Buffer) -> None:
        vk.vkDestroyBuffer(self._device, buffer.handle, None)
        vk.vkFreeMemory(self._device, buffer.memory, None)

    def upload(self, arrays: list[np.ndarray]) -> tuple[Buffer, list[Buffer]]:
        """One GPU buffer holding all arrays, and the part each of them occupies."""
        offsets, total = [], 0
        for array in arrays:
            offsets.append(total)
            total += -(-array.nbytes // self._alignment) * self._alignment
        staging, target = self.buffer(total, host=True), None
        try:
            for array, offset in zip(arrays, offsets):
                staging.view[offset : offset + array.nbytes] = np.ascontiguousarray(array).reshape(-1).view(np.uint8)
            target = self.buffer(total)
            program = Program(self)
            program.copy(staging, target, total)
            program.finish()
            program.run()
            program.close()
        finally:
            self.free(staging)
        return target, [target.part(o, a.nbytes) for a, o in zip(arrays, offsets)]

    # -- shaders ----------------------------------------------------------------------------

    def pipelines(self, wanted: list[tuple]) -> list[Pipeline]:
        """wanted: (source, defines, bindings, bytes of parameters, subgroup size or 0)."""
        with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            binaries = list(pool.map(lambda w: compile_shader(w[0], w[1]), wanted))
        return [self._pipeline(code, *w[2:]) for code, w in zip(binaries, wanted)]

    def _pipeline(self, code: bytes, bindings: int, parameters: int, subgroup: int) -> Pipeline:
        d, stage = self._device, vk.VK_SHADER_STAGE_COMPUTE_BIT
        set_layout = vk.vkCreateDescriptorSetLayout(d, vk.VkDescriptorSetLayoutCreateInfo(pBindings=[
            vk.VkDescriptorSetLayoutBinding(binding=i, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                            descriptorCount=1, stageFlags=stage) for i in range(bindings)
        ]), None)  # fmt: skip
        self._owned.append((vk.vkDestroyDescriptorSetLayout, set_layout))
        layout = vk.vkCreatePipelineLayout(d, vk.VkPipelineLayoutCreateInfo(
            pSetLayouts=[set_layout],
            pPushConstantRanges=[vk.VkPushConstantRange(stageFlags=stage, offset=0, size=parameters)],
        ), None)  # fmt: skip
        self._owned.append((vk.vkDestroyPipelineLayout, layout))
        module = vk.vkCreateShaderModule(d, vk.VkShaderModuleCreateInfo(codeSize=len(code), pCode=code), None)
        size, flags = None, 0
        if subgroup:
            size = vk.VkPipelineShaderStageRequiredSubgroupSizeCreateInfo(requiredSubgroupSize=subgroup)
            flags = REQUIRE_FULL_SUBGROUPS
        program = vk.VkPipelineShaderStageCreateInfo(pNext=size, flags=flags, stage=stage, module=module, pName="main")
        info = vk.VkComputePipelineCreateInfo(stage=program, layout=layout)
        try:
            handle = vk.vkCreateComputePipelines(d, vk.VK_NULL_HANDLE, 1, [info], None)[0]
        finally:
            vk.vkDestroyShaderModule(d, module, None)
        self._owned.append((vk.vkDestroyPipeline, handle))
        return Pipeline(handle, layout, set_layout, bindings, parameters)

    def close(self) -> None:
        if self._device:
            vk.vkDeviceWaitIdle(self._device)
            for destroy, handle in reversed(self._owned):
                destroy(self._device, handle, None)
            vk.vkDestroyFence(self._device, self._fence, None)
            vk.vkDestroyCommandPool(self._device, self._commands, None)
            vk.vkDestroyDevice(self._device, None)
        vk.vkDestroyInstance(self._instance, None)
        self._device = None


class Program:
    """Dispatches recorded once and run many times, each one after the previous."""

    SETS = 256

    def __init__(self, device: Device):
        self._d = device
        self._pools: list = []
        self._left = 0
        self._buffers: list = []
        self._current = None

    def _command(self):
        if self._current is None:
            self._current = vk.vkAllocateCommandBuffers(self._d._device, vk.VkCommandBufferAllocateInfo(
                commandPool=self._d._commands, level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY, commandBufferCount=1
            ))[0]  # fmt: skip
            self._buffers.append(self._current)
            vk.vkBeginCommandBuffer(self._current, vk.VkCommandBufferBeginInfo())
        return self._current

    def split(self) -> None:
        """End the current submission, so that no single one keeps the GPU busy for long."""
        if self._current is not None:
            vk.vkEndCommandBuffer(self._current)
            self._current = None

    finish = split

    def _barrier(self, command) -> None:
        shader, copy = vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_TRANSFER_BIT
        everything = vk.VK_ACCESS_MEMORY_READ_BIT | vk.VK_ACCESS_MEMORY_WRITE_BIT
        vk.vkCmdPipelineBarrier(
            command, shader | copy, shader | copy | vk.VK_PIPELINE_STAGE_HOST_BIT, 0,
            1, [vk.VkMemoryBarrier(srcAccessMask=vk.VK_ACCESS_MEMORY_WRITE_BIT, dstAccessMask=everything)],
            0, None, 0, None,
        )  # fmt: skip

    def copy(self, source: Buffer, target: Buffer, size: int) -> None:
        command = self._command()
        region = vk.VkBufferCopy(srcOffset=source.offset, dstOffset=target.offset, size=size)
        vk.vkCmdCopyBuffer(command, source.handle, target.handle, 1, [region])
        self._barrier(command)

    def clear(self, target: Buffer, offset: int, size: int) -> None:
        command = self._command()
        vk.vkCmdFillBuffer(command, target.handle, target.offset + offset, size, 0)
        self._barrier(command)

    def dispatch(self, pipeline: Pipeline, buffers: list[Buffer], parameters: tuple, groups: int,
                 kinds: str = "") -> None:  # fmt: skip
        d = self._d._device
        if not self._left:
            size = vk.VkDescriptorPoolSize(type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=self.SETS * 5)
            info = vk.VkDescriptorPoolCreateInfo(maxSets=self.SETS, pPoolSizes=[size])
            self._pools.append(vk.vkCreateDescriptorPool(d, info, None))
            self._left = self.SETS
        self._left -= 1
        assert len(buffers) == pipeline.bindings
        chosen = vk.vkAllocateDescriptorSets(d, vk.VkDescriptorSetAllocateInfo(
            descriptorPool=self._pools[-1], pSetLayouts=[pipeline.set_layout]
        ))[0]  # fmt: skip
        infos = [vk.VkDescriptorBufferInfo(buffer=b.handle, offset=b.offset, range=b.size) for b in buffers]
        writes = [
            vk.VkWriteDescriptorSet(dstSet=chosen, dstBinding=i, descriptorCount=1, pBufferInfo=[info],
                                    descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            for i, info in enumerate(infos)
        ]  # fmt: skip
        vk.vkUpdateDescriptorSets(d, len(writes), writes, 0, None)
        command, point = self._command(), vk.VK_PIPELINE_BIND_POINT_COMPUTE
        vk.vkCmdBindPipeline(command, point, pipeline.handle)
        vk.vkCmdBindDescriptorSets(command, point, pipeline.layout, 0, 1, [chosen], 0, None)
        data = struct.pack(kinds or f"<{len(parameters)}I", *parameters)
        pointer = vk.ffi.from_buffer(data)
        vk.vkCmdPushConstants(command, pipeline.layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, len(data), pointer)
        across = min(groups, GROUPS_X)
        vk.vkCmdDispatch(command, across, -(-groups // across), 1)
        self._barrier(command)

    def run(self) -> None:
        d = self._d
        try:
            infos = [vk.VkSubmitInfo(pCommandBuffers=[b]) for b in self._buffers]
            vk.vkQueueSubmit(d._queue, len(infos), infos, d._fence)
            vk.vkWaitForFences(d._device, 1, [d._fence], vk.VK_TRUE, TIMEOUT)
            vk.vkResetFences(d._device, 1, [d._fence])
        except vk.VkError as error:
            raise EnhancerError(f"The GPU failed during neural rendering: {error!r}") from error

    def close(self) -> None:
        if self._buffers:
            vk.vkFreeCommandBuffers(self._d._device, self._d._commands, len(self._buffers), self._buffers)
        for pool in self._pools:
            vk.vkDestroyDescriptorPool(self._d._device, pool, None)
        self._buffers, self._pools = [], []
