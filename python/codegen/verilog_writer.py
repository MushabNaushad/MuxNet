import numpy as np
import os

LUT2_FUNC = """\
    // lut2(t, a, b) = t[{a,b}],  t = {d3, d2, d1, d0}
    function automatic logic lut2(input logic [3:0] t, input logic a, input logic b);
        lut2 = t[{a, b}];
    endfunction
"""

def write_dense(hw, layer_name, n_in, n_out):
    indices = hw[f"{layer_name}_indices"]
    luts = hw[f"{layer_name}_luts"]
    os.makedirs("rtl", exist_ok=True)
    lut_strings = ["".join(map(str, row[::-1])) for row in luts]

    with open(f"rtl/{layer_name}.sv", "w", encoding="utf-8") as f:
            f.write(f"module {layer_name} (\n")
            f.write(f"    input  logic [{n_in - 1}:0] x,\n")     
            f.write(f"    output logic [{n_out - 1}:0] y\n")
            f.write(");\n")
            f.write(LUT2_FUNC)

            for n, ((i0, i1), t) in enumerate(zip(indices, luts)):
                f.write(f"   assign y[{n}] = lut2( 4'b{lut_strings[n]}, x[{i0}], x[{i1}]);\n")
            
            f.write("endmodule\n")

def write_conv(hw, layer_name, width, wires):
    indices = hw[f"{layer_name}_indices"]
    luts = hw[f"{layer_name}_luts"]
    os.makedirs("rtl", exist_ok=True)
    
    with open(f"rtl/{layer_name}.sv", "w", encoding="utf-8") as f:
            f.write(f"module {layer_name}_top (\n")
            f.write(f"    input logic [{width - 1}:0] x,\n")
            f.write(f"    output logic [{len(indices)-1}:0] y\n")
            f.write( ");\n")
            f.write(LUT2_FUNC)                                         # FIX: add the function
            f.write(f"   logic [{wires - 1}:0] connect;\n")            # FIX: wires - 1, and \n

            for n, (i, t) in enumerate(zip(indices, luts)):
                for j in range(4):
                    f.write(f"   assign connect[{6*n + j}] = lut2(4'b{t[j][3]}{t[j][2]}{t[j][1]}{t[j][0]}, x[{i[2*j]}], x[{i[2*j + 1]}]);\n")

                f.write(f"   assign connect[{6*n + 4}] = lut2(4'b{t[4][3]}{t[4][2]}{t[4][1]}{t[4][0]}, connect[{6*n}], connect[{6*n + 1}]);\n")
                f.write(f"   assign connect[{6*n + 5}] = lut2(4'b{t[5][3]}{t[5][2]}{t[5][1]}{t[5][0]}, connect[{6*n + 2}], connect[{6*n + 3}]);\n")

                f.write(f"   assign y[{n}] = lut2(4'b{t[6][3]}{t[6][2]}{t[6][1]}{t[6][0]}, connect[{6*n + 4}], connect[{6*n + 5}]);\n")
            f.write("endmodule\n")
    
hw = np.load("muxnet_hw.npz")

write_dense(hw, "fc1", 768, 3000)
write_dense(hw, "fc2", 3000 ,3000)
write_dense(hw, "fc3", 3000 ,1800)
write_conv(hw, "conv1", 27, 96)
write_conv(hw, "conv2", 144, 192)

