"""Apply dispatch and combine schedules to the checked EP4 header."""

import string


def route_dispatch(header, config):
    # One dispatch sweep assigns at most one top-k route per lane.
    # Reuse its atomic return value as an offset within that CTA.
    if "c" in config:
        key = "read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx)"
        pos = header.index(key)
        header = (
            header[:pos]
            + """const bool single_sweep = num_tokens <= kNumSMs * kNumDispatchWarps * kNumTokensPerWarp;
        int saved_expert = -1;
        uint32_t saved_idx = 0, saved_offset = 0;
        """
            + header[pos:]
        )
        header = header.replace(
            "atomicAdd_block(shared_storage.expert_token_count + expert_idx, 1);",
            """saved_expert = expert_idx;
           saved_idx = token_topk_idx;
           saved_offset = atomicAdd_block(shared_storage.expert_token_count + expert_idx, 1);""",
            1,
        )
        pos = header.index(key, header.index(key) + len(key))
        header = header[:pos] + header[pos:].replace(
            "read_topk_idx([&]", "const auto publish_route = [&]", 1
        )
        header = header.replace(
            "const auto dst_slot_idx = atomicAdd_block(",
            """const auto dst_slot_idx = single_sweep ?
                shared_storage.expert_token_count[expert_idx] + saved_offset : atomicAdd_block(""",
        )
        end = header.index("});", pos)
        header = (
            header[:end]
            + """};
        if (single_sweep) {
            if (saved_expert >= 0) publish_route(saved_idx, saved_expert);
        } else {
            read_topk_idx(publish_route);
        }"""
            + header[end + 3 :]
        )
    if "y" in config:
        # With a single sending CTA its prefix is zero and the grid sum
        # equals its own count. Preserve every inter-rank synchronization.
        pos = header.index("uint32_t expert_send_status[")
        header = (
            header[:pos]
            + """const bool one_sender = num_tokens <= kNumDispatchWarps * kNumTokensPerWarp;
        """
            + header[pos:]
        )
        header = header.replace(
            "expert_send_status[j] = static_cast<uint32_t>(\n                    ptx::atomic_add(",
            "expert_send_status[j] = one_sender ? static_cast<uint32_t>(num_tokens_to_expert) : static_cast<uint32_t>(\n                    ptx::atomic_add(",
        )
        header = header.replace(
            "shared_storage.expert_token_count[i] = expert_send_status[j];",
            "shared_storage.expert_token_count[i] = one_sender ? 0u : expert_send_status[j];",
        )
        header = header.replace(
            "expert_send_status[j] = static_cast<uint32_t>(*workspace.get_expert_send_count_ptr(i));",
            "if (!one_sender) expert_send_status[j] = static_cast<uint32_t>(*workspace.get_expert_send_count_ptr(i));",
        )
    return header


def grouped(header, width):
    header = (
        header.replace(
            "constexpr uint32_t kNumChunkSlots = 3;",
            f"""static_assert(!kUseFp8Combine && !kWithPostExpertNorm && !kHasShared && kNumTopk == 8);
        constexpr uint32_t kSlotGroup = {width};
        constexpr uint32_t kNumChunkSlots = kSlotGroup + 1;""",
        )
        .replace(
            "(epilogue_warp_idx + kNumEpilogueWarps * 2) * kNumChunkBytes",
            "(epilogue_warp_idx + kNumEpilogueWarps * kSlotGroup) * kNumChunkBytes",
        )
        .replace(
            "constexpr bool kWaitPerSlot = not kWithPostExpertNorm;",
            "constexpr bool kWaitPerSlot = false;",
        )
    )
    start = header.index("uint32_t mask = total_mask;")
    end = header.index("float slot_scale", start)
    # One barrier arrival covers exactly the live slots in this group.
    # The peer acquire precedes all TMA reads, even across partial masks.
    body = """float2 reduced[kNumUint4PerLane * kNumElemsPerUint4] = {};
                for (uint32_t base = 0; base < kNumTopk; base += kSlotGroup) {
                    const uint32_t live = (total_mask >> base) & ((1u << kSlotGroup) - 1);
                    if (!live) continue;
                    if (cute::elect_one_sync()) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kSlotGroup; ++i) {
                            if (!(live & (1u << i))) continue;
                            const auto input = buffer.combine_token_buffer.get_rank_buffer(base + i)
                                .get_data_buffer(token_idx).get_base_ptr();
                            ptx::tma_load_1d(combine_load_buffer[i],
                                math::advance_ptr<uint8_t>(input, chunk_byte_offset),
                                combine_load_barriers[0], kNumLoadBytesPerChunk);
                        }
                        ptx::mbarrier_arrive_and_set_tx(combine_load_barriers[0], __popc(live) * kNumLoadBytesPerChunk);
                    }
                    __syncwarp();
                    combine_load_barriers[0]->wait(combine_phase);
                    combine_phase ^= 1;
                    #pragma unroll
                    for (uint32_t i = 0; i < kSlotGroup; ++i) {
                        if (!(live & (1u << i))) continue;
                        const int active_slot = base + i;
                        load_stage_idx = i;
                        """
    header = header[:start] + body + header[end:]
    start = header.index("cutlass::arch::fence_view_async_shared();", start)
    end = header.index("active_slot = next_slot;", start) + len(
        "active_slot = next_slot;"
    )
    return (
        header[:start]
        + """}
                    cutlass::arch::fence_view_async_shared();
                    __syncwarp();"""
        + header[end:]
    )


def combine(header, config):
    chunks = config.lstrip(string.ascii_lowercase)
    if chunks in ("4", "7", "14", "28"):
        # Split only the BF16 reduction. Each lane still accumulates
        # all its selected experts in the original order.
        start = header.index("constexpr uint32_t kNumChunks =\n")
        end = header.index(";", start)
        header = (
            header[:start]
            + f"static_assert(!kUseFp8Combine && !kWithPostExpertNorm && !kBroadcastY);\n        constexpr uint32_t kNumChunks = {chunks}"
            + header[end:]
        )
    if "m" in config or "n" in config:
        return grouped(header, 4 if "m" in config else 8)
    if "i" in config:
        # Use the existing warp-wide acquire before any lane reads the
        # peer-written BF16 slots. Map the same vectors directly to lanes.
        header = header.replace(
            "constexpr bool kWaitPerSlot = not kWithPostExpertNorm;",
            "static_assert(!kUseFp8Combine && !kWithPostExpertNorm && !kHasShared);\n            constexpr bool kWaitPerSlot = false;",
        )
        start = header.index(
            "if (cute::elect_one_sync())", header.index("const auto move_mask_and_load")
        )
        end = header.index("return static_cast<int>(slot_idx);", start)
        header = header[:start] + header[end:]
        start = header.index(
            "combine_load_barriers[load_stage_idx]->wait(combine_phase);", start
        )
        end = header.index("float slot_scale", start)
        header = (
            header[:start]
            + """const auto* slot_vectors = reinterpret_cast<const uint4*>(
                        math::advance_ptr<uint8_t>(buffer.combine_token_buffer.get_rank_buffer(active_slot)
                            .get_data_buffer(token_idx).get_base_ptr(), chunk_byte_offset));
                    """
            + header[end:]
        )
        pos = header.index(
            "const auto uint4_values = combine_load_buffer[load_stage_idx]",
            header.index("for (uint32_t j = 0; j < kNumUint4PerLane;", start),
        )
        end = header.index(";", pos)
        header = (
            header[:pos]
            + "const auto uint4_values = slot_vectors[j * 32 + lane_idx]"
            + header[end:]
        )
    if "j" in config:
        # In the direct path each routed slot owns disjoint addresses.
        # Expose all slot loads while preserving the FP32 add sequence.
        if "i" not in config:
            raise ValueError("Unrolled reduction requires direct loads")
        start = header.index("uint32_t mask = total_mask;")
        end = header.index("const auto* slot_vectors", start)
        header = (
            header[:start]
            + """float2 reduced[kNumUint4PerLane * kNumElemsPerUint4] = {};
                #pragma unroll
                for (int active_slot = 0; active_slot < kNumTopk; ++active_slot) {
                    if (!(total_mask & (1u << active_slot))) continue;
                    """
            + header[end:]
        )
        start = header.index("cutlass::arch::fence_view_async_shared();", start)
        end = header.index("active_slot = next_slot;", start) + len(
            "active_slot = next_slot;"
        )
        header = header[:start] + header[end:]
    if "w" in config:
        # Only the wait loop updates readiness. Carry its last uniform
        # vote to the next slot, preserving every acquire on pending lanes.
        header = (
            header.replace(
                "bool is_lane_ready = not is_routed;",
                "bool is_lane_ready = not is_routed;\n            uint32_t ready_mask = __ballot_sync(0xffffffff, is_lane_ready);",
            )
            .replace(
                "if (__ballot_sync(0xffffffff, is_lane_ready) >> slot_idx & 1)",
                "if (ready_mask >> slot_idx & 1)",
            )
            .replace(
                "return (__ballot_sync(0xffffffff, is_lane_ready) >> slot_idx & 1) != 0;",
                "ready_mask = __ballot_sync(0xffffffff, is_lane_ready);\n                    return (ready_mask >> slot_idx & 1) != 0;",
            )
        )
    return header
