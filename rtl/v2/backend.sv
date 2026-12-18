module backend (
    input  logic         clk,
    input  logic         rst,
    input  logic         in_valid,        // = collect_flat out_valid
    input  logic [767:0] data_in,         // = collect_flat data_out (flat vector)
    output logic [5:0]   cls,             // predicted class 0..35
    output logic [5:0]   best,            // top-1 popcount
    output logic [5:0]   second,          // top-2 popcount
    output logic [5:0]   counts [36],     // all 36 popcounts
    output logic         out_valid        // 1-cycle pulse when results are ready
);
    // ---------------- fc layers (combinational) ----------------
    logic [2999:0] fc1_out;
    logic [2999:0] fc2_out;
    logic [2999:0] fc3_out;
    logic [1799:0] fc4_out;

    fc1 u_fc1 (.x(data_in), .y(fc1_out));
    fc2 u_fc2 (.x(fc1_out), .y(fc2_out));
    fc3 u_fc3 (.x(fc2_out), .y(fc3_out));
    fc4 u_fc4 (.x(fc3_out), .y(fc4_out));

    // ---------------- popcount + argmax scan ----------------
    classify #(.CLASS_WIDTH(50)) u_classify (
        .clk(clk), .rst(rst),
        .data_in(fc4_out), .in_valid(in_valid),
        .data_out(cls),
        .best(best), .second(second),
        .counts(counts),
        .out_valid(out_valid)
    );

endmodule
