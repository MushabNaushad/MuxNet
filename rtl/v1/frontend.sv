module frontend (
    input  logic         clk,
    input  logic         rst,
    input  logic [7:0]   pixel,
    input  logic         in_valid,
    output logic [767:0] data_out,
    output logic         out_valid
);
    logic [2:0] t;
    logic       out_valid_th;

    therm #(.N(3), .TH({8'd192, 8'd128, 8'd64})) u_therm (
        .pixel(pixel), .in_valid(in_valid),
        .t(t), .out_valid(out_valid_th)
    );

    logic [2:0]  w1_00, w1_01, w1_02, w1_10, w1_11, w1_12, w1_20, w1_21, w1_22;
    logic        out_valid_win1;

    window3x3 #(.W(16), .C(3), .H(24)) u_win1 (
        .clk(clk), .rst(rst),
        .in_valid(out_valid_th), .in_data(t),
        .w00(w1_00), .w01(w1_01), .w02(w1_02),
        .w10(w1_10), .w11(w1_11), .w12(w1_12),
        .w20(w1_20), .w21(w1_21), .w22(w1_22),
        .out_valid(out_valid_win1),
        .out_y(), .out_x(), .out_last()
    );

    logic [26:0] c1_in;
    logic [15:0] c1_out;

    for (genvar c = 0; c < 3; c++) begin : gen_pack1
        assign c1_in[c*9 +: 9] = {w1_22[c], w1_21[c], w1_20[c],
                                  w1_12[c], w1_11[c], w1_10[c],
                                  w1_02[c], w1_01[c], w1_00[c]};
    end

    conv1_top u_conv1 (.x(c1_in), .y(c1_out));

    logic [15:0] p1_out;
    logic        out_valid_p1;

    pool2x2 #(.W(16), .H(24), .C(16)) u_pool1 (
        .clk(clk), .rst(rst),
        .in_data(c1_out), .in_valid(out_valid_win1),
        .data_out(p1_out), .out_valid(out_valid_p1),
        .out_y(), .out_x(), .out_last()
    );

    logic [15:0] w2_00, w2_01, w2_02, w2_10, w2_11, w2_12, w2_20, w2_21, w2_22;
    logic        out_valid_win2;

    window3x3 #(.W(8), .C(16), .H(12)) u_win2 (
        .clk(clk), .rst(rst),
        .in_valid(out_valid_p1), .in_data(p1_out),
        .w00(w2_00), .w01(w2_01), .w02(w2_02),
        .w10(w2_10), .w11(w2_11), .w12(w2_12),
        .w20(w2_20), .w21(w2_21), .w22(w2_22),
        .out_valid(out_valid_win2),
        .out_y(), .out_x(), .out_last()
    );

    logic [143:0] c2_in;
    logic [31:0]  c2_out;

    for (genvar c = 0; c < 16; c++) begin : gen_pack2
        assign c2_in[c*9 +: 9] = {w2_22[c], w2_21[c], w2_20[c],
                                  w2_12[c], w2_11[c], w2_10[c],
                                  w2_02[c], w2_01[c], w2_00[c]};
    end

    conv2_top u_conv2 (.x(c2_in), .y(c2_out));

    logic [31:0] p2_out;
    logic        out_valid_p2;

    pool2x2 #(.W(8), .H(12), .C(32)) u_pool2 (
        .clk(clk), .rst(rst),
        .in_data(c2_out), .in_valid(out_valid_win2),
        .data_out(p2_out), .out_valid(out_valid_p2),
        .out_y(), .out_x(), .out_last()
    );

    collect_flat #(.C(32), .W(4), .H(6)) u_flat (
        .clk(clk), .rst(rst),
        .data_in(p2_out), .in_valid(out_valid_p2),
        .out_valid(out_valid), .data_out(data_out)
    );

endmodule
