import pytest

from fpga_core_resources import (
    Architecture,
    FIFOBram,
    FIFOUram,
    MACFixed,
    MACFloat32,
    PIPOBram,
    PIPOUram,
    RAMBram,
    RAMUram,
)


class TestMACFixed:
    @pytest.mark.parametrize(
        "a, b, expected_dsp",
        [
            # Table Row 1: Max (27, 18) -> 1
            (10, 10, 1),
            (27, 18, 1),
            (18, 27, 1),
            # Table Row 2: Max (35, 27) -> 2
            (28, 18, 2),  # Exceeds 27 on one side
            (35, 27, 2),
            # Table Row 3: Max (44, 18) -> 2
            # Note: (44, 18) fits in row 3. (35, 27) fits in row 2.
            # If we have (40, 10), it fits (44, 18).
            (40, 10, 2),
            # Table Row 4: Max (52, 27) -> 3
            (45, 27, 3),
            # Table Row 5: Max (61, 18) -> 3
            (60, 10, 3),
            # Table Row 6: Max (44, 35) -> 4
            (44, 35, 4),
            # Table Row 7: Max (69, 27) -> 4
            (65, 25, 4),
            # Table Row 8: Max (78, 18) -> 4
            (78, 18, 4),
        ],
    )
    def test_dsp_table_logic(self, a, b, expected_dsp):
        """
        Parametrized test to cover the DSP look-up table logic in MACFixed.
        """
        mac = MACFixed(Architecture.ultrascale, a_bits=a, b_bits=b)
        assert mac.resources.DSP == expected_dsp, f"Failed for {a}x{b}"

    def test_too_large_error(self):
        with pytest.raises(ValueError, match="Cannot map MACFixed operands"):
            MACFixed(Architecture.ultrascale, a_bits=100, b_bits=100)

    def test_validation(self):
        with pytest.raises(ValueError, match="a_bits"):
            MACFixed(Architecture.ultrascale, a_bits=0, b_bits=16)

    @pytest.mark.parametrize("a, b", [(16, 16), (27, 24), (24, 27)])
    def test_versal_dsp_table_logic(self, a, b):
        mac = MACFixed(Architecture.versal, a_bits=a, b_bits=b)
        assert mac.resources.DSP == 1
        assert mac.architecture == Architecture.versal

    @pytest.mark.parametrize("a, b", [(28, 24), (27, 25)])
    def test_versal_too_large_error(self, a, b):
        with pytest.raises(ValueError, match="Cannot map MACFixed operands"):
            MACFixed(Architecture.versal, a_bits=a, b_bits=b)


class TestMACFloat32:
    def test_versal_resources_and_properties(self):
        mac = MACFloat32(Architecture.versal)
        assert mac.resources.FF == 1
        assert mac.resources.LUT == 2
        assert mac.resources.BRAM == 0
        assert mac.resources.URAM == 0
        assert mac.resources.DSP == 1
        assert mac.properties["MAC_II"] == 1

    def test_ultrascale_resources_and_properties(self):
        mac = MACFloat32(Architecture.ultrascale)
        assert mac.resources.FF == 313
        assert mac.resources.LUT == 561
        assert mac.resources.BRAM == 0
        assert mac.resources.URAM == 0
        assert mac.resources.DSP == 3
        assert mac.properties["MAC_II"] == 3


class TestFIFOBRAM:
    @pytest.mark.parametrize(
        (
            "architecture, width, depth, expected_brams, "
            "expected_hw_width, expected_hw_depth, expected_individual"
        ),
        [
            # --- UltraScale single-port BRAM FIFO modes ---
            (Architecture.ultrascale, 4, 4096, 1, 4, 4096, 1),
            (Architecture.ultrascale, 18, 1024, 1, 18, 1024, 1),
            (Architecture.ultrascale, 36, 512, 1, 36, 512, 1),
            (Architecture.ultrascale, 72, 512, 2, 72, 512, 1),
            # --- Versal single-port BRAM FIFO modes ---
            # Versal starts at 9-bit mode in this model.
            (Architecture.versal, 1, 100, 1, 9, 2048, 1),
            (Architecture.versal, 9, 2048, 1, 9, 2048, 1),
            (Architecture.versal, 18, 1024, 1, 18, 1024, 1),
            (Architecture.versal, 36, 512, 1, 36, 512, 1),
            (Architecture.versal, 72, 512, 2, 72, 512, 1),
        ],
    )
    def test_fifo_fitting(
        self,
        architecture,
        width,
        depth,
        expected_brams,
        expected_hw_width,
        expected_hw_depth,
        expected_individual,
    ):
        fifo = FIFOBram(architecture, bitwidth=width, depth=depth)

        assert fifo.resources.BRAM == expected_brams
        assert fifo.resources.URAM == 0
        assert fifo.properties["hardware_bitwidth"] == expected_hw_width
        assert fifo.properties["hardware_depth"] == expected_hw_depth
        assert fifo.properties["individual_memories"] == expected_individual

    def test_depth_stacking_logic(self):
        # Request: 18-bit width, 3000 depth.
        # UltraScale 18-bit mode has depth 1024.
        # Needed: ceil(3000 / 1024) = 3 units.
        fifo = FIFOBram(Architecture.ultrascale, bitwidth=18, depth=3000)

        assert fifo.resources.BRAM == 3
        assert fifo.properties["hardware_bitwidth"] == 18
        assert fifo.properties["hardware_depth"] == 3 * 1024
        assert fifo.properties["individual_memories"] == 1

    def test_large_width_depth_stacking(self):
        # Request: 72-bit width, 1000 depth.
        # UltraScale 72-bit mode has depth 512 and cost 2.
        # Needed: ceil(1000 / 512) = 2 units.
        # Total BRAM cost: 2 units * cost 2 = 4.
        fifo = FIFOBram(Architecture.ultrascale, bitwidth=72, depth=1000)

        assert fifo.resources.BRAM == 4
        assert fifo.properties["hardware_bitwidth"] == 72
        assert fifo.properties["hardware_depth"] == 1024
        assert fifo.properties["individual_memories"] == 1

    def test_versal_wide_bitwidth_split(self):
        # 100 bits cannot fit in one Versal single-port BRAM FIFO mode.
        # Greedy split:
        #   72 bits -> cost 2 BRAMs
        #   28 bits -> fits in 36-bit mode -> cost 1 BRAM
        fifo = FIFOBram(Architecture.versal, bitwidth=100, depth=512)
        props = fifo.properties

        assert fifo.resources.BRAM == 3
        assert props["individual_memories"] == 2
        assert props["hardware_bitwidth"] == 108
        assert props["hardware_depth"] == 512
        assert props["hardware_size"] == 108 * 512

        breakdown = props["individual_memory_breakdown"]
        assert [
            (
                item["requested_bitwidth"],
                item["hardware_bitwidth"],
                item["hardware_depth"],
                item["BRAM"],
            )
            for item in breakdown
        ] == [
            (72, 72, 512, 2),
            (28, 36, 512, 1),
        ]

    def test_ultrascale_wide_bitwidth_split(self):
        # 100 bits cannot fit in one UltraScale single-port BRAM FIFO mode.
        # Greedy split:
        #   72 bits -> cost 2 BRAMs
        #   28 bits -> fits in 36-bit mode -> cost 1 BRAM
        fifo = FIFOBram(Architecture.ultrascale, bitwidth=100, depth=512)
        props = fifo.properties

        assert fifo.resources.BRAM == 3
        assert props["individual_memories"] == 2
        assert props["hardware_bitwidth"] == 108
        assert props["hardware_depth"] == 512

        breakdown = props["individual_memory_breakdown"]
        assert [
            (
                item["requested_bitwidth"],
                item["hardware_bitwidth"],
                item["BRAM"],
            )
            for item in breakdown
        ] == [
            (72, 72, 2),
            (28, 36, 1),
        ]

    def test_ultrascale_wide_bitwidth_with_mixed_depth_modes(self):
        # 80 bits becomes:
        #   72 bits -> 72 x 512 mode, cost 2
        #   8 bits  -> 9 x 2048 mode, cost 1
        #
        # Note:
        #   hardware_size is the sum of actual allocated hardware storage,
        #   not hardware_bitwidth * hardware_depth.
        fifo = FIFOBram(Architecture.ultrascale, bitwidth=80, depth=100)
        props = fifo.properties

        assert fifo.resources.BRAM == 3
        assert props["individual_memories"] == 2
        assert props["hardware_bitwidth"] == 81
        assert props["hardware_depth"] == 2048
        assert props["hardware_size"] == (72 * 512) + (9 * 2048)

    def test_invalid_config(self):
        with pytest.raises(ValueError, match="bitwidth"):
            FIFOBram(Architecture.ultrascale, bitwidth=0, depth=10)

        with pytest.raises(ValueError, match="depth"):
            FIFOBram(Architecture.ultrascale, bitwidth=10, depth=0)


class TestFIFOUram:
    @pytest.mark.parametrize(
        (
            "architecture, width, depth, expected_urams, "
            "expected_hw_width, expected_hw_depth, expected_individual"
        ),
        [
            # --- UltraScale URAM FIFO mode ---
            (Architecture.ultrascale, 72, 4096, 1, 72, 4096, 1),
            (Architecture.ultrascale, 10, 100, 1, 72, 4096, 1),
            # --- Versal URAM FIFO modes ---
            (Architecture.versal, 9, 32768, 1, 9, 32768, 1),
            (Architecture.versal, 10, 100, 1, 18, 16384, 1),
            (Architecture.versal, 36, 8192, 1, 36, 8192, 1),
            (Architecture.versal, 72, 4096, 1, 72, 4096, 1),
        ],
    )
    def test_uram_fitting(
        self,
        architecture,
        width,
        depth,
        expected_urams,
        expected_hw_width,
        expected_hw_depth,
        expected_individual,
    ):
        fifo = FIFOUram(architecture, bitwidth=width, depth=depth)

        assert fifo.resources.URAM == expected_urams
        assert fifo.resources.BRAM == 0
        assert fifo.properties["hardware_bitwidth"] == expected_hw_width
        assert fifo.properties["hardware_depth"] == expected_hw_depth
        assert fifo.properties["individual_memories"] == expected_individual

    def test_ultrascale_depth_stacking(self):
        # UltraScale URAM FIFO mode is 72 x 4096.
        # Requested depth 5000 therefore needs two depth-stacked URAMs.
        fifo = FIFOUram(Architecture.ultrascale, bitwidth=72, depth=5000)

        assert fifo.resources.URAM == 2
        assert fifo.properties["hardware_bitwidth"] == 72
        assert fifo.properties["hardware_depth"] == 2 * 4096
        assert fifo.properties["individual_memories"] == 1

    def test_versal_depth_stacking(self):
        # 9-bit Versal URAM FIFO mode has depth 32768.
        # Requested depth 40000 needs two stacked URAMs.
        fifo = FIFOUram(Architecture.versal, bitwidth=9, depth=40000)

        assert fifo.resources.URAM == 2
        assert fifo.properties["hardware_bitwidth"] == 9
        assert fifo.properties["hardware_depth"] == 2 * 32768
        assert fifo.properties["individual_memories"] == 1

    def test_ultrascale_wide_bitwidth_split(self):
        # UltraScale has only the 72-bit URAM mode.
        # 100 bits becomes:
        #   72 bits -> 1 URAM
        #   28 bits -> 1 URAM using another 72-bit mode
        fifo = FIFOUram(Architecture.ultrascale, bitwidth=100, depth=4096)
        props = fifo.properties

        assert fifo.resources.URAM == 2
        assert props["individual_memories"] == 2
        assert props["hardware_bitwidth"] == 144
        assert props["hardware_depth"] == 4096
        assert props["hardware_size"] == 144 * 4096

        breakdown = props["individual_memory_breakdown"]
        assert [
            (
                item["requested_bitwidth"],
                item["hardware_bitwidth"],
                item["hardware_depth"],
                item["URAM"],
            )
            for item in breakdown
        ] == [
            (72, 72, 4096, 1),
            (28, 72, 4096, 1),
        ]

    def test_versal_wide_bitwidth_split(self):
        # Versal has 9/18/36/72-bit URAM FIFO modes.
        # 100 bits becomes:
        #   72 bits -> 72 x 4096 mode
        #   28 bits -> 36 x 8192 mode
        fifo = FIFOUram(Architecture.versal, bitwidth=100, depth=4096)
        props = fifo.properties

        assert fifo.resources.URAM == 2
        assert props["individual_memories"] == 2
        assert props["hardware_bitwidth"] == 108
        assert props["hardware_depth"] == 8192
        assert props["hardware_size"] == (72 * 4096) + (36 * 8192)

        breakdown = props["individual_memory_breakdown"]
        assert [
            (
                item["requested_bitwidth"],
                item["hardware_bitwidth"],
                item["hardware_depth"],
                item["URAM"],
            )
            for item in breakdown
        ] == [
            (72, 72, 4096, 1),
            (28, 36, 8192, 1),
        ]

    def test_efficiency_properties_ultrascale(self):
        # Width 36 uses a 72-bit UltraScale URAM mode.
        # Depth 2048 uses half of the 4096 available depth.
        fifo = FIFOUram(Architecture.ultrascale, bitwidth=36, depth=2048)
        props = fifo.properties["efficiency"]

        assert props["width_utilization"] == 0.5
        assert props["depth_utilization"] == 0.5
        assert props["size_utilization"] == 0.25

    def test_efficiency_properties_versal(self):
        # Width 36 fits exactly in the Versal 36 x 8192 mode.
        # Depth 4096 uses half of that mode's available depth.
        fifo = FIFOUram(Architecture.versal, bitwidth=36, depth=4096)
        props = fifo.properties["efficiency"]

        assert props["width_utilization"] == 1.0
        assert props["depth_utilization"] == 0.5
        assert props["size_utilization"] == 0.5

    def test_invalid_config(self):
        with pytest.raises(ValueError, match="bitwidth"):
            FIFOUram(Architecture.ultrascale, bitwidth=0, depth=100)

        with pytest.raises(ValueError, match="depth"):
            FIFOUram(Architecture.ultrascale, bitwidth=10, depth=0)


class TestRAMBram:
    @pytest.mark.parametrize(
        (
            "architecture, width, depth, ports, expected_brams, "
            "expected_hw_width, expected_individual"
        ),
        [
            # --- 1 PORT UltraScale ---
            # Fits in 18Kb SDP mode: 36 x 512, cost 1.
            (Architecture.ultrascale, 36, 512, 1, 1, 36, 1),
            # Fits in 36Kb SDP mode: 72 x 512, cost 2.
            (Architecture.ultrascale, 72, 512, 1, 2, 72, 1),
            # Narrow width, high depth mode.
            (Architecture.ultrascale, 1, 16384, 1, 1, 1, 1),
            # Depth stacking: 36 wide, 1024 deep.
            # 1-port table uses 36 x 512, so it needs 2 units.
            (Architecture.ultrascale, 36, 1024, 1, 2, 36, 1),
            # --- 2 PORT UltraScale ---
            # Fits in 18Kb TDP mode.
            (Architecture.ultrascale, 18, 1024, 2, 1, 18, 1),
            # Width 36 in 2-port mode uses 36Kb TDP mode, cost 2.
            (Architecture.ultrascale, 36, 1024, 2, 2, 36, 1),
            # Small depth still uses the 36Kb TDP mode for 36-bit width.
            (Architecture.ultrascale, 36, 512, 2, 2, 36, 1),
            # --- Versal ---
            # Versal does not have the 1/2/4-bit BRAM modes in this model.
            # A 1-bit memory therefore fits into the 9-bit mode.
            (Architecture.versal, 1, 100, 1, 1, 9, 1),
            (Architecture.versal, 9, 2048, 1, 1, 9, 1),
            (Architecture.versal, 36, 1024, 2, 2, 36, 1),
        ],
    )
    def test_bram_fitting(
        self,
        architecture,
        width,
        depth,
        ports,
        expected_brams,
        expected_hw_width,
        expected_individual,
    ):
        ram = RAMBram(architecture, bitwidth=width, depth=depth, ports=ports)

        assert ram.resources.BRAM == expected_brams
        assert ram.properties["requested_ports"] == ports
        assert ram.properties["hardware_bitwidth"] == expected_hw_width
        assert ram.properties["individual_memories"] == expected_individual

    def test_versal_1_port_wide_bitwidth_split(self):
        # 100 bits cannot fit in one Versal 1-port BRAM mode.
        # Greedy split:
        #   72 bits -> cost 2 BRAMs
        #   28 bits -> fits in 36-bit mode -> cost 1 BRAM
        ram = RAMBram(Architecture.versal, bitwidth=100, depth=512, ports=1)
        props = ram.properties

        assert ram.resources.BRAM == 3
        assert props["individual_memories"] == 2
        assert props["hardware_bitwidth"] == 108
        assert props["hardware_depth"] == 512
        assert props["hardware_size"] == 108 * 512

        breakdown = props["individual_memory_breakdown"]
        assert [
            (
                item["requested_bitwidth"],
                item["hardware_bitwidth"],
                item["hardware_depth"],
                item["BRAM"],
            )
            for item in breakdown
        ] == [
            (72, 72, 512, 2),
            (28, 36, 512, 1),
        ]

    def test_ultrascale_2_port_wide_bitwidth_split(self):
        # UltraScale 2-port max mode is 36 bits.
        # 40 bits becomes:
        #   36 bits -> cost 2 BRAMs
        #   4 bits  -> cost 1 BRAM
        ram = RAMBram(Architecture.ultrascale, bitwidth=40, depth=100, ports=2)
        props = ram.properties

        assert ram.resources.BRAM == 3
        assert props["individual_memories"] == 2
        assert props["hardware_bitwidth"] == 40

        breakdown = props["individual_memory_breakdown"]
        assert [
            (
                item["requested_bitwidth"],
                item["hardware_bitwidth"],
                item["BRAM"],
            )
            for item in breakdown
        ] == [
            (36, 36, 2),
            (4, 4, 1),
        ]

    def test_ultrascale_1_port_wide_bitwidth_with_mixed_depth_modes(self):
        # 80 bits becomes:
        #   72 bits -> 72 x 512 mode, cost 2
        #   8 bits  -> 9 x 2048 mode, cost 1
        #
        # Note:
        #   hardware_size is the sum of actual allocated hardware storage,
        #   not hardware_bitwidth * hardware_depth.
        ram = RAMBram(Architecture.ultrascale, bitwidth=80, depth=100, ports=1)
        props = ram.properties

        assert ram.resources.BRAM == 3
        assert props["individual_memories"] == 2
        assert props["hardware_bitwidth"] == 81
        assert props["hardware_depth"] == 2048
        assert props["hardware_size"] == (72 * 512) + (9 * 2048)

    def test_invalid_config(self):
        with pytest.raises(ValueError, match="bitwidth"):
            RAMBram(Architecture.ultrascale, bitwidth=0, depth=1024, ports=1)

        with pytest.raises(ValueError, match="depth"):
            RAMBram(Architecture.ultrascale, bitwidth=18, depth=0, ports=1)

        with pytest.raises(ValueError, match="must be 1 or 2"):
            RAMBram(Architecture.ultrascale, bitwidth=18, depth=1024, ports=3)


class TestRAMUram:
    @pytest.mark.parametrize(
        (
            "architecture, width, depth, expected_urams, "
            "expected_hw_width, expected_hw_depth"
        ),
        [
            # --- UltraScale ---
            # UltraScale URAM has one modeled mode: 72 x 4096.
            (Architecture.ultrascale, 72, 4096, 1, 72, 4096),
            (Architecture.ultrascale, 10, 100, 1, 72, 4096),
            # --- Versal ---
            # Versal URAM has narrower modes with larger depths.
            (Architecture.versal, 9, 32768, 1, 9, 32768),
            (Architecture.versal, 10, 100, 1, 18, 16384),
            (Architecture.versal, 36, 8192, 1, 36, 8192),
            (Architecture.versal, 72, 4096, 1, 72, 4096),
        ],
    )
    def test_uram_fitting(
        self,
        architecture,
        width,
        depth,
        expected_urams,
        expected_hw_width,
        expected_hw_depth,
    ):
        ram = RAMUram(architecture, bitwidth=width, depth=depth)

        assert ram.resources.URAM == expected_urams
        assert ram.resources.BRAM == 0
        assert ram.properties["hardware_bitwidth"] == expected_hw_width
        assert ram.properties["hardware_depth"] == expected_hw_depth
        assert ram.properties["individual_memories"] == 1

    def test_ultrascale_uram_stacking(self):
        # UltraScale URAM mode is 72 x 4096.
        # Requested depth 8192 therefore needs two depth-stacked URAMs.
        ram = RAMUram(Architecture.ultrascale, bitwidth=72, depth=8192, ports=1)

        assert ram.resources.URAM == 2
        assert ram.properties["hardware_depth"] == 8192
        assert ram.properties["individual_memories"] == 1

    def test_ultrascale_uram_wide_bitwidth_split(self):
        # UltraScale has only the 72-bit URAM mode.
        # 100 bits becomes:
        #   72 bits -> 1 URAM
        #   28 bits -> 1 URAM using another 72-bit mode
        ram = RAMUram(Architecture.ultrascale, bitwidth=100, depth=4096, ports=1)
        props = ram.properties

        assert ram.resources.URAM == 2
        assert props["individual_memories"] == 2
        assert props["hardware_bitwidth"] == 144
        assert props["hardware_depth"] == 4096
        assert props["hardware_size"] == 144 * 4096

        breakdown = props["individual_memory_breakdown"]
        assert [
            (
                item["requested_bitwidth"],
                item["hardware_bitwidth"],
                item["hardware_depth"],
                item["URAM"],
            )
            for item in breakdown
        ] == [
            (72, 72, 4096, 1),
            (28, 72, 4096, 1),
        ]

    def test_versal_uram_wide_bitwidth_split(self):
        # Versal has 9/18/36/72-bit URAM modes.
        # 100 bits becomes:
        #   72 bits -> 72 x 4096 mode
        #   28 bits -> 36 x 8192 mode
        ram = RAMUram(Architecture.versal, bitwidth=100, depth=4096, ports=1)
        props = ram.properties

        assert ram.resources.URAM == 2
        assert props["individual_memories"] == 2
        assert props["hardware_bitwidth"] == 108
        assert props["hardware_depth"] == 8192
        assert props["hardware_size"] == (72 * 4096) + (36 * 8192)

        breakdown = props["individual_memory_breakdown"]
        assert [
            (
                item["requested_bitwidth"],
                item["hardware_bitwidth"],
                item["hardware_depth"],
                item["URAM"],
            )
            for item in breakdown
        ] == [
            (72, 72, 4096, 1),
            (28, 36, 8192, 1),
        ]

    def test_versal_uram_depth_stacking(self):
        # 9-bit Versal URAM mode has depth 32768.
        # Requested depth 40000 needs two stacked URAMs.
        ram = RAMUram(Architecture.versal, bitwidth=9, depth=40000, ports=1)

        assert ram.resources.URAM == 2
        assert ram.properties["hardware_bitwidth"] == 9
        assert ram.properties["hardware_depth"] == 65536
        assert ram.properties["individual_memories"] == 1

    def test_efficiency_properties_ultrascale(self):
        # Width 36 uses a 72-bit UltraScale URAM mode.
        # Depth 2048 uses half of the 4096 available depth.
        ram = RAMUram(Architecture.ultrascale, bitwidth=36, depth=2048)
        props = ram.properties["efficiency"]

        assert props["width_utilization"] == 0.5
        assert props["depth_utilization"] == 0.5
        assert props["size_utilization"] == 0.25

    def test_efficiency_properties_versal(self):
        # Width 36 fits exactly in the Versal 36 x 8192 mode.
        # Depth 4096 uses half of that mode's available depth.
        ram = RAMUram(Architecture.versal, bitwidth=36, depth=4096)
        props = ram.properties["efficiency"]

        assert props["width_utilization"] == 1.0
        assert props["depth_utilization"] == 0.5
        assert props["size_utilization"] == 0.5

    def test_invalid_config(self):
        with pytest.raises(ValueError, match="bitwidth"):
            RAMUram(Architecture.ultrascale, bitwidth=0, depth=100)

        with pytest.raises(ValueError, match="depth"):
            RAMUram(Architecture.ultrascale, bitwidth=10, depth=0)

        with pytest.raises(ValueError, match="ports"):
            RAMUram(Architecture.ultrascale, bitwidth=72, depth=100, ports=2)


class TestPIPOBram:
    def test_power_of_two_no_padding(self):
        pipo = PIPOBram(Architecture.ultrascale, bitwidth=36, depth=512)
        assert pipo.resources.BRAM == 1
        assert pipo.properties["pipo"] is True
        assert pipo.properties["hardware_size"] == 36 * 512

        alloc = pipo.properties["pipo_resource_allocation"]
        assert alloc["requested_BRAM"] == 1
        assert alloc["allocated_BRAM"] == 1
        assert alloc["padding_BRAM"] == 0
        assert alloc["padding_size_bits"] == 0
        assert alloc["resource_utilization"] == 1.0

    def test_rounds_up_to_power_of_two(self):
        # Versal 100-bit x 512 splits into 72x512 (2 BRAM) + 36x512 (1 BRAM) = 3 base BRAMs.
        # PIPO rounds 3 -> 4 BRAMs (+1 BRAM18 padding = 18 * 1024 bits).
        pipo = PIPOBram(Architecture.versal, bitwidth=100, depth=512, ports=1)
        assert pipo.resources.BRAM == 4

        expected_hw_size = (72 * 512 + 36 * 512) + 18 * 1024
        assert pipo.properties["hardware_size"] == expected_hw_size
        assert pipo.properties["efficiency"]["size_utilization"] == pytest.approx(
            (100 * 512) / expected_hw_size
        )

        alloc = pipo.properties["pipo_resource_allocation"]
        assert alloc["requested_BRAM"] == 3
        assert alloc["allocated_BRAM"] == 4
        assert alloc["padding_BRAM"] == 1
        assert alloc["padding_size_bits"] == 18 * 1024
        assert alloc["resource_utilization"] == 0.75

    def test_depth_stacking_rounds_five_to_eight(self):
        pipo = PIPOBram(Architecture.ultrascale, bitwidth=36, depth=2500)
        assert pipo.resources.BRAM == 8
        assert pipo.properties["pipo_resource_allocation"]["requested_BRAM"] == 5
        assert pipo.properties["pipo_resource_allocation"]["padding_BRAM"] == 3


class TestPIPOUram:
    def test_power_of_two_no_padding(self):
        pipo = PIPOUram(Architecture.ultrascale, bitwidth=72, depth=4096)
        assert pipo.resources.URAM == 1
        assert pipo.properties["pipo"] is True
        assert pipo.properties["hardware_size"] == 72 * 4096

        alloc = pipo.properties["pipo_resource_allocation"]
        assert alloc["requested_URAM"] == 1
        assert alloc["allocated_URAM"] == 1
        assert alloc["padding_URAM"] == 0
        assert alloc["padding_size_bits"] == 0
        assert alloc["resource_utilization"] == 1.0

    def test_depth_stacking_rounds_three_to_four(self):
        # UltraScale 72-bit x 10000 needs ceil(10000 / 4096) = 3 URAMs -> PIPO rounds to 4.
        pipo = PIPOUram(Architecture.ultrascale, bitwidth=72, depth=10000)
        assert pipo.resources.URAM == 4

        expected_hw_size = (72 * 12288) + 288 * 1024
        assert pipo.properties["hardware_size"] == expected_hw_size
        assert pipo.properties["efficiency"]["size_utilization"] == pytest.approx(
            (72 * 10000) / expected_hw_size
        )

        alloc = pipo.properties["pipo_resource_allocation"]
        assert alloc["requested_URAM"] == 3
        assert alloc["allocated_URAM"] == 4
        assert alloc["padding_URAM"] == 1
        assert alloc["padding_size_bits"] == 288 * 1024
        assert alloc["resource_utilization"] == 0.75

    def test_versal_wide_split_rounds_three_to_four(self):
        # Versal 160-bit x 4096 splits into 72 + 72 + 18 = 3 base URAMs -> PIPO rounds to 4.
        pipo = PIPOUram(Architecture.versal, bitwidth=160, depth=4096)
        assert pipo.resources.URAM == 4
        assert pipo.properties["pipo_resource_allocation"]["requested_URAM"] == 3
        assert pipo.properties["pipo_resource_allocation"]["padding_URAM"] == 1
